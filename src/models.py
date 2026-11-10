# models.py
"""Model architectures for RoomSense headcount estimation."""

import torch
from torch import nn

NUM_CLASSES = 5  # Headcount classes: 0, 1, 2, 3, 4


class HuaweiExampleModel(nn.Module):
    """Baseline provided by Huawei."""

    def __init__(self):
        super().__init__()
        self.classifier = nn.Linear(3, NUM_CLASSES)

    def forward(self, frames, intervals):
        components = frames.abs().mean(dim=(1, 2, 3)).mean(dim=0)
        interval = intervals.mean().reshape(1)
        features = torch.cat((components, interval))
        return self.classifier(features)


class ExtendedStatisticalFeatures(nn.Module):
    """
    Extracts 9 extended statistical features from CSI and ATI.
    """

    def forward(self, frames, intervals):
        signal = frames.abs().reshape(-1, 2)
        mean = signal.mean(dim=0)
        std = signal.std(dim=0, unbiased=False)
        minimum = signal.amin(dim=0)
        maximum = signal.amax(dim=0)
        interval = intervals.mean().reshape(1)

        return torch.cat((mean, std, minimum, maximum, interval))


class StatisticalMLP(nn.Module):
    """
    Multilayer Perceptron using 9 statistical features.
    Architecture: 9 -> 32 -> 16 -> 5
    """

    def __init__(self):
        super().__init__()
        self.feature_extractor = ExtendedStatisticalFeatures()
        self.network = nn.Sequential(
            nn.Linear(9, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, NUM_CLASSES),
        )

    def forward(self, frames, intervals):
        features = self.feature_extractor(frames, intervals)
        return self.network(features)


# Backward compatibility aliases
ExampleModel = HuaweiExampleModel