"""A digit expert using only joint bends, finger distances, and hand presence."""
from torch import nn
import torch

from train_focus import FocusClassifier


class DescriptorProjection(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(56, 160)

    def forward(self, features):
        # FocusClassifier's shared feature contract: presence at 132:134,
        # invariant joint/fingertip descriptors at 161:215. Exclude position.
        return self.linear(torch.cat((features[..., 132:134], features[..., 161:215]), dim=-1))


class ShapeClassifier(nn.Module):
    def __init__(self, *, angles=True, spatial=False, recent=True, num_classes=23):
        super().__init__()
        if not angles or spatial:
            raise ValueError('Shape expert requires joint descriptors and excludes spatial features')
        self.model = FocusClassifier(angles=True, spatial=False, recent=recent, num_classes=num_classes)
        self.model.frame[0] = DescriptorProjection()

    def forward(self, x):
        return self.model(x)
