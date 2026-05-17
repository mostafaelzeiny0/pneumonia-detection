import torch
import torch.nn as nn
from torchvision import models

def build_model(num_classes=2, dropout=0.3):
    """
    Load pretrained EfficientNet-B0 and replace the classifier head.
    We freeze the early layers and only train the later ones + head.
    """
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)

    # Freeze early layers (feature extractor)
    for name, param in model.named_parameters():
        if "features.0" in name or "features.1" in name or "features.2" in name:
            param.requires_grad = False

    # Replace classifier head
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, 256),
        nn.ReLU(),
        nn.Dropout(p=dropout / 2),
        nn.Linear(256, num_classes)
    )

    return model

def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters:     {total:,}")
    print(f"Trainable parameters: {trainable:,}")
    return trainable