"""Pre-trained ImageNet models for Transfer Learning.
Weights come from torchvision. Only the last layer is replaced by a new
6-class classifier. With freeze_backbone=True only this new layer is trained(feature extraction)
Otherwise the whole network is fine-tuned."""

import torch.nn as nn
import timm
from torchvision import models

def freeze_all_except(model, trainable_layer):
    """Turn off gradients for every parameter, except those of trainable_layer."""
    for param in model.parameters():
        param.requires_grad = False
    for param in trainable_layer.parameters():
        param.requires_grad = True

def build_resnet18(num_classes=6, freeze_backbone=False):
    """ResNet-18 pre-trained on ImageNet, with a new 6-class last layer."""
    weights = models.ResNet18_Weights.IMAGENET1K_V1
    model = models.resnet18(weights=weights)

    # ResNet-18 ends with fc = Linear(512, 1000), one output per ImageNet class
    in_features = model.fc.in_features # 512
    model.fc = nn.Linear(in_features, num_classes)

    if freeze_backbone:
        freeze_all_except(model, model.fc)
    return model

def build_efficientnet_b0(num_classes=6, freeze_backbone=False):
    """EfficientNet-B0 pre-trained on ImageNet, with a new 6-class last layer."""
    weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1
    model = models.efficientnet_b0(weights=weights)

    # classifier = Sequential(Dropout(0.2), Linear(1280, 1000)); just the Linear is replaced using classifier[1].
    in_features = model.classifier[1].in_features # 1280
    model.classifier[1] = nn.Linear(in_features, num_classes)

    if freeze_backbone:
        freeze_all_except(model, model.classifier)
    return model

def build_vit_tiny(num_classes=6):
    """ViT-Tiny (patch 16, 224x224 input) pre-trained on ImageNet, from the timm library.
    Same architecture family as the vit_scratch, but larger (D = 192, L = 12, h = 3)
    and pre-trained on more data."""

    # num_classes=6 replaces the original 1000-class head with a new 6-class layer
    model = timm.create_model("vit_tiny_patch16_224", pretrained=True, num_classes=num_classes)
    return model