# Sources

Where each piece of code comes from, what was taken and what was changed.
This file is the basis for the contributions table in Section 3 of the report.

| File / part | Source | What was taken | What I changed or wrote | Why |
| `notebooks/main.ipynb`: Drive mount and unzip | Google Colab docs, "External data: Local Files, Drive, Sheets, and Cloud Storage" (https://colab.research.google.com/notebooks/io.ipynb) | The `drive.mount()` call | Extraction to Colab's local disk, skip if already extracted, image count check | Reading images from local disk is much faster than from Drive |
| `src/models/cnn.py`: `TutorialCNN` | [49] Sadhu (2023), Medium tutorial | Architecture (Conv32-Pool-Conv64-Pool-Flatten-Dropout 0.5-Dense 6, ReLU), Adam, 10 epochs, batch 64, 150x150 input | Ported from Keras to PyTorch; lr = 0.001; ImageNet normalization instead of 1/255; softmax left to the loss; cosine learning-rate schedule; evaluated on a held-out validation split | The project's required starting point, reproduced as faithfully as the tutorial allows |
| `src/models/cnn.py`: `SceneCNN` | VGG-style blocks: Simonyan & Zisserman (2015); BatchNorm: Ioffe & Szegedy (2015); global average pooling: Lin et al. (2014), "Network in Network" | Block pattern Conv 3x3 -> BatchNorm -> ReLU -> MaxPool, and GAP instead of large fully connected layers | One configurable class for 3 sizes (channels from YAML); dropout before the classifier | Compare model sizes with the same design; GAP removes ~96% of the parameters that TutorialCNN spends on its last layer |