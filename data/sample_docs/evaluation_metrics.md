# Classification metrics

**Accuracy** is the share of predictions that are correct. It is misleading on imbalanced data: if 95% of emails are not spam, a model that never predicts spam is 95% accurate and useless.

**Precision** is the share of predicted positives that are truly positive: TP / (TP + FP). High precision means few false alarms.

**Recall** (sensitivity) is the share of actual positives the model finds: TP / (TP + FN). High recall means few missed cases. In disease screening, recall is usually the priority, because a missed case costs more than a false alarm.

**F1 score** is the harmonic mean of precision and recall: 2 · P · R / (P + R). It is high only when both are high.

**Confusion matrix.** A table of true positives, false positives, true negatives and false negatives. It shows which classes the model confuses.

**ROC curve and AUROC.** The ROC curve plots the true positive rate against the false positive rate at every decision threshold. The area under it (AUROC) is the probability that the model ranks a random positive above a random negative. 0.5 is random guessing and 1.0 is perfect ranking. AUROC does not depend on the chosen threshold.

**Precision–recall curve and average precision.** More informative than ROC when positives are rare, because it ignores the large number of true negatives.

**Threshold choice.** Most classifiers output a score. The default threshold of 0.5 is rarely optimal; choose it on the validation set for the precision/recall balance the application needs.
