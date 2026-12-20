# Convolutional networks and transfer learning

A **convolutional neural network (CNN)** applies small learned filters across an image. Early layers detect edges and textures; deeper layers combine them into parts and objects. Pooling or strided convolutions reduce spatial size, and weight sharing keeps the parameter count low compared with fully connected layers.

Well-known architectures:

- **ResNet** introduced residual (skip) connections, which let gradients flow through very deep networks. ResNet50 has 50 layers.
- **DenseNet** connects every layer to all later layers in a block, reusing features. DenseNet121 is widely used for chest X-rays.
- **EfficientNet** scales depth, width and input resolution together with a compound coefficient; EfficientNet-B0 is the smallest.
- **ConvNeXt** modernizes the CNN with design choices borrowed from vision transformers, such as larger kernels and LayerNorm.

**Transfer learning** starts from a network pretrained on a large dataset such as ImageNet and adapts it to a new task. Two common modes:

- **Linear probe / feature extraction.** Freeze the backbone and train only a new final layer. Fast and works with little data.
- **Fine-tuning.** Unfreeze some or all layers and train with a small learning rate. Usually more accurate when enough data is available.

**Grad-CAM** explains a CNN prediction by weighting the last convolutional feature maps with the gradients of the target class, producing a heatmap of the regions that drove the prediction. It is useful for spotting shortcut learning, where the model looks at markers, text or devices in the image instead of the actual pathology.
