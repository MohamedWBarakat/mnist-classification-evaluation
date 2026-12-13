# Explain a confident mistake

Start with the split: 48,000 train, 6,000 selection, 6,000 calibration and 10,000 final test images. Explain what each block is allowed to influence.

In workbench.py:
1. CONFIGS fixes the four candidates. All use the same epochs and batch size, not equal compute or equal parameter counts.
2. Selection locks the family before calibration and test labels are used.
3. confidence_policy uses held-out calibration errors and acceptance counts to choose the cutoff. Below-cutoff predictions are flagged for a person before use; no completed reviews are implied.
4. policy_metrics uses accepted images, not all images, as the accepted-error denominator.
5. case_report keeps the full confusion matrix and a deliberately selected gallery of mistakes.

Show a rotation case whose accepted error exceeds the calibration target. Explain why keeping that result is more informative than quietly changing the threshold after seeing the test. Compare parameter count and fit time before calling the budget equal compute.
