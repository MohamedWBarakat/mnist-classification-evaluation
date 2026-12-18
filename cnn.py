"""Separate, fixed CNN follow-up. The four original experiments stay frozen."""

import json
import platform
from pathlib import Path
from workbench import np, SEED, train_test_split, policy_metrics, confidence_policy

ROOT = Path(__file__).resolve().parent


def calibration(p, y):
    correct = p.argmax(1) == y
    bins = []
    for i in range(10):
        hit = np.minimum((10 * p.max(1)).astype(int), 9) == i
        if hit.any():
            bins.append(
                dict(
                    bin=i,
                    n=int(hit.sum()),
                    confidence=float(p[hit].max(1).mean()),
                    accuracy=float(correct[hit].mean()),
                )
            )
    return dict(
        bins=bins,
        ece=sum(b["n"] * abs(b["accuracy"] - b["confidence"]) for b in bins) / len(y),
    )


def run():
    import tensorflow as tf
    from scipy.special import softmax
    from scipy.optimize import minimize_scalar

    tf.keras.utils.set_random_seed(SEED)
    tf.config.experimental.enable_op_determinism()
    (x, y), (xt, yt) = tf.keras.datasets.mnist.load_data()
    train, held = train_test_split(
        np.arange(len(y)), test_size=0.2, random_state=SEED, stratify=y
    )
    selection, cal = train_test_split(
        held, test_size=0.5, random_state=43, stratify=y[held]
    )
    x = x.astype("float32") / 255
    xt = xt.astype("float32") / 255
    L = tf.keras.layers
    model = tf.keras.Sequential(
        [
            L.Input((28, 28)),
            L.Reshape((28, 28, 1)),
            L.Conv2D(8, 5, activation="relu"),
            L.MaxPool2D(2),
            L.Conv2D(16, 3, activation="relu"),
            L.MaxPool2D(2),
            L.Flatten(),
            L.Dense(10),
        ]
    )
    model.compile(
        optimizer="adam",
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=["accuracy"],
    )

    def batches(a, b):
        d = tf.data.Dataset.from_tensor_slices((x[a], y[a]))
        if b:
            d = d.shuffle(4096, seed=SEED)
        opt = tf.data.Options()
        opt.threading.private_threadpool_size = 1
        return d.batch(128).with_options(opt)

    h = model.fit(
        batches(train, True),
        validation_data=batches(selection, False),
        epochs=10,
        verbose=2,
    )
    z = model(x[cal]).numpy().astype(float)

    def loss(t):
        return -np.log(softmax(z / t, axis=1)[np.arange(len(cal)), y[cal]]).mean()

    temp = float(minimize_scalar(loss, bounds=(0.2, 4), method="bounded").x)
    cutoff = confidence_policy(softmax(z / temp, axis=1), y[cal])
    test = model(xt).numpy().astype(float)
    probs = softmax(test / temp, axis=1)
    result = dict(
        tensorflow=tf.__version__,
        keras=tf.keras.__version__,
        python=platform.python_version(),
        parameters=model.count_params(),
        selection_accuracy=h.history["val_accuracy"][-1],
        temperature=temp,
        cutoff=cutoff,
        before=calibration(softmax(test, axis=1), yt),
        after=calibration(probs, yt),
        metrics=policy_metrics(probs, yt, cutoff),
        curve=[
            dict(threshold=t, **policy_metrics(probs, yt, t))
            for t in [0.5, 0.7, 0.8, 0.85, 0.9, 0.95, 0.97, 0.99, 0.999]
        ],
    )
    (ROOT / "cnn.json").write_text(json.dumps(result, indent=2))
    weights = [w.flatten().tolist() for w in model.get_weights()]
    template = (ROOT / "draw.template.html").read_text(encoding="utf-8")
    (ROOT / "draw.html").write_text(
        template.replace("/*WEIGHTS*/", json.dumps(weights)).replace(
            "/*RESULT*/", json.dumps(result)
        ),
        encoding="utf-8",
    )
    print(result["metrics"])


if __name__ == "__main__":
    run()
