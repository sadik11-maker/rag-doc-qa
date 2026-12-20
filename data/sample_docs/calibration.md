# Model calibration

A classifier is **calibrated** when its predicted probabilities match observed frequencies: among all cases where it predicts 0.8, about 80% should be positive. A model can rank cases well (high AUROC) and still be badly calibrated, for example always too confident.

**Reliability diagram.** Group predictions into bins by predicted probability and plot the mean prediction against the observed positive rate in each bin. A calibrated model lies on the diagonal. Points below the diagonal mean overconfidence.

**Expected Calibration Error (ECE).** The weighted average, over bins, of the gap between mean predicted probability and observed accuracy. Lower is better and 0 is perfect. ECE depends on the binning; adaptive (equal-count) bins are more stable than equal-width bins when most predictions are near 0.

**Brier score.** The mean squared error between predicted probabilities and the 0/1 labels. It measures calibration and discrimination together; lower is better.

**Fixing calibration after training:**

- **Temperature scaling.** Divide the logits by a single learned temperature T > 0, fitted on the validation set. It does not change the ranking, so AUROC stays the same. It is the standard fix for overconfident neural networks.
- **Platt scaling.** Fit a logistic regression on the model's scores.
- **Isotonic regression.** A non-parametric monotone mapping; flexible but needs more validation data.

Deep networks trained with cross-entropy are often overconfident, especially large ones. Calibration also tends to degrade under dataset shift, when test data comes from a different hospital, device or population than the training data.
