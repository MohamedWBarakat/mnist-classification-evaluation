# MNIST classification and confidence

Draw a digit and compare the result with the model’s confidence. A small convolutional network reached **98.43%** on 10,000 MNIST test images. At its calibration cutoff of 0.70, it flagged 182 images. Browser handwriting is a different input, so try changing the shape of a 7.

[**Draw a digit**](https://dw733.github.io/applied-data-science-portfolio/digits.html) · [Download HTML](https://github.com/dw733/mnist-classification-evaluation/raw/refs/heads/main/draw.html)

![MNIST classification and confidence interactive preview](preview.png)

This follow-up uses the original split and ten epochs. The test set had already been used in the earlier study. I kept the original four-model result separate. For the CNN, temperature scaling and cutoff selection use the same calibration block. [Calibration results](cnn.json) include confidence bins and the coverage curve. In a separate environment, install `requirements-cnn.txt` and run `python cnn.py` to rebuild the drawing page.

[![Project checks](https://github.com/dw733/mnist-classification-evaluation/actions/workflows/workbench.yml/badge.svg)](https://github.com/dw733/mnist-classification-evaluation/actions/workflows/workbench.yml)

## Original four-model comparison

This project extends the MNIST experiment beyond a single accuracy score. The workbench compares four networks under the same training budget, investigates confident mistakes and evaluates a routing policy that flags predictions below a calibrated confidence cutoff for a person before use. This is a simulated routing policy; no completed human review is claimed.

**Open [workbench.html](workbench.html) after downloading or cloning the repository.** It is self-contained and needs no server, login or CDN. Choose an input condition and actual digit to inspect the error gallery.

## The comparison

Every model uses 10 epochs, batch size 128 and the same 48,000 training images. The remaining original training images are split into 6,000 selection and 6,000 calibration images. The separate 10,000-image MNIST test set is evaluated after model selection.

- Model family is selected by final selection accuracy, then loss.
- The routing threshold is chosen on the held-out calibration set to maximise auto-decision coverage while meeting a 1% calibration error target. Predictions below the cutoff are flagged for a person before use; the experiment measures routing, not completed reviews.
- Clean and stress results do not change the selected family or threshold.
- Equal epochs and batches do not imply equal compute; parameter counts and measured training times are recorded.

The best model selected on the selection set is **Wider 256**. Its accuracy on the unmodified, held-out 10,000-image MNIST test set is **97.82%**. With the routing cutoff **0.9** chosen on the held-out calibration set and then frozen, the policy auto-decides **95.29%** of unmodified held-out test images, with **0.619%** error among those auto-decided images. This measures the accuracy/coverage trade-off at that cutoff; predictions below it are flagged for a person before use. Rotation stress raises accepted error above the calibration target; the workbench shows that failure.

[Complete evidence](workbench_artifacts/evidence.json) · [Experiment code](workbench.py) · [Policy tests](test_workbench.py)

## Reproduce it

Use a separate Python 3.10–3.12 virtual environment for the TensorFlow dependencies.

```bash
python -m pip install -r requirements-workbench.txt
python workbench.py --epochs 10
python -m unittest test_workbench -v
```

The first run downloads MNIST. All training and evaluation run locally. The report and evidence JSON are regenerated. The selected checkpoint is saved locally and excluded from Git.

## Degradation testing

Rotation, blur and reduced contrast are separate evaluations on transformed copies of the held-out MNIST test images. The model and calibration-derived routing threshold stay frozen; the reports measure both overall test accuracy degradation and the accuracy/coverage trade-off among auto-decided cases.

## Why the errors matter

The gallery shows selected high-confidence mistakes, not a representative random sample. The confusion matrix uses the full selected condition. Rotation, blur and reduced contrast retain the original labels but change input quality. Softmax confidence is not calibrated certainty, and the calibration target is not a future guarantee.

MNIST does not establish performance on work forms, maintenance records or other documents. It is an educational test bed for evaluation and review decisions.

## Original coursework

This workbench replaced an earlier MLflow training pipeline. That pipeline, its [coursework report](docs/coursework-report.md) and its [DagsHub runs](https://dagshub.com/dw733/assignment3-mnist-mlflow) are kept for record; their 50-epoch baseline versus 10-epoch alternatives are historical runs, separate from the equal-budget workbench. Nothing in the current workbench uses MLflow. The historical learning-curve image below comes from that earlier local baseline, not from the workbench.

![Historical local-baseline learning curves](assets/tensorboard-learning-curves.png)

[Walkthrough](docs/INTERVIEW_GUIDE.md).

[Verification record](docs/VERIFICATION.md)

Coursework with a personal extension. AI assistance used for development and documentation.
