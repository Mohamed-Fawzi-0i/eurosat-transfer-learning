"""The three models the project compares."""
from __future__ import annotations

import torch
from torch import nn
from torchvision import models


def build_resnet18(num_classes: int, pretrained: bool = True) -> nn.Module:
    """ResNet18 with its final layer replaced for our number of classes.

    `pretrained=True` downloads weights trained on ImageNet (1.28M images,
    1000 classes). That is the "transfer": we inherit everything those
    weights learned and only re-point the last layer at EuroSAT.
    """
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def freeze_all(model: nn.Module) -> None:
    """Stop gradients for every parameter (feature-extraction mode)."""
    for param in model.parameters():
        param.requires_grad = False


def unfreeze_last_block(model: nn.Module) -> None:
    """Let the last residual block and the classifier learn.

    layer4 is where ImageNet features become task-specific, so it is the
    cheapest block to fine-tune and usually where most of the gain is.
    """
    for param in model.parameters():
        param.requires_grad = False
    for param in model.layer4.parameters():
        param.requires_grad = True
    for param in model.fc.parameters():
        param.requires_grad = True


class SmallCNN(nn.Module):
    """A small convolutional net trained from random weights.

    This is the control group: same data, same epochs, no pretraining. The gap
    between this and the fine-tuned ResNet18 is what transfer learning bought.
    """

    def __init__(self, num_classes: int, in_channels: int = 3):
        super().__init__()

        def block(cin: int, cout: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(cin, cout, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
                nn.Conv2d(cout, cout, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )

        self.stem = nn.Sequential(
            # A stride-2 first convolution halves the resolution immediately, so
            # the heavy blocks run at 64px instead of 128px. Without it this
            # baseline needs hours on a CPU.
            nn.Conv2d(in_channels, 32, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.features = nn.Sequential(
            block(32, 32),
            block(32, 64),
            block(64, 128),
            block(128, 256),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(self.stem(x)))
