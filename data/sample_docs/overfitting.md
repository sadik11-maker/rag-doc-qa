# Overfitting and regularization

Overfitting happens when a model learns the noise in its training data instead of the general pattern. The usual sign is a training loss that keeps falling while the validation loss stops improving and then starts to rise. An overfit model scores well on data it has seen and poorly on new data.

Underfitting is the opposite problem: the model is too simple to capture the pattern, so both training and validation error stay high.

Common ways to reduce overfitting:

- **More data.** More varied examples make it harder to memorize noise. Data augmentation (flips, crops, small rotations for images; synonym replacement or back-translation for text) is a cheap way to add variety.
- **L2 regularization (weight decay).** Adds a penalty proportional to the squared size of the weights, which pushes the model towards smaller, smoother weights.
- **L1 regularization.** Penalizes the absolute size of the weights and tends to drive some of them to exactly zero, which also acts as feature selection.
- **Dropout.** Randomly sets a fraction of neuron activations to zero during training, typically 10–50%, so the network cannot rely on any single unit. Dropout is switched off at inference time.
- **Early stopping.** Monitor the validation loss and stop training when it has not improved for a set number of epochs (the patience), then keep the best checkpoint.
- **Simpler models.** Fewer layers, fewer parameters or shallower trees reduce capacity.

The bias–variance trade-off describes the tension: simple models have high bias and low variance, complex models have low bias and high variance. The goal is the point where total error on unseen data is lowest.
