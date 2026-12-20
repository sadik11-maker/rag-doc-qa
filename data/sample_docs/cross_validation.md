# Cross-validation and data splits

A model must be judged on data it never saw during training. The simplest approach is a hold-out split: for example 70% training, 15% validation and 15% test. The validation set is used to tune hyperparameters and choose checkpoints; the test set is touched only once, at the very end, to report the final number.

**k-fold cross-validation** splits the data into k equal folds. The model is trained k times, each time holding out a different fold for evaluation, and the k scores are averaged. Five and ten folds are common choices. It gives a more stable estimate than a single split, at k times the training cost.

**Stratified k-fold** keeps the class proportions the same in every fold. It matters for imbalanced datasets, where a random fold might contain very few positive examples.

**Group (patient-level) splits.** When several samples come from the same person, device or document, all of them must go into the same fold. Otherwise the model can recognize the person rather than learn the task, and the score is inflated. This is called data leakage. In medical imaging, for example, all X-rays of one patient must stay in one fold.

**Time-series splits.** For data ordered in time, always train on the past and evaluate on the future; shuffling would leak future information into training.

Other common sources of leakage: fitting a scaler or tokenizer on the full dataset before splitting, removing duplicates after splitting, and using features that are only known after the outcome.
