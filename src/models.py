# Architecture of the model

import torch
from torch import nn

NUM_CLASSES = 5  # headcount 0..4


class ExampleModel(nn.Module):
    """Simple neural network for headcount classification."""

    def __init__(self):
        """Initialize the model with a single linear classification layer."""
        super().__init__()
        self.classifier = nn.Linear(3, NUM_CLASSES)

    def forward(self, frames, intervals):
        """
        Process CSI frames and ATI intervals to produce class scores.

        Args:
            frames: CSI tensor of shape (600, 1, 3, 1024, 2) (real/imaginary parts).
            intervals: ATI tensor of shape (600,).

        Returns:
            A tensor of shape (5,) containing the class scores (logits).
        """
        components = frames.abs().mean(dim=(1, 2, 3)).mean(dim=0)
        interval = intervals.mean().reshape(1)
        return self.classifier(torch.cat((components, interval)))

""" Comprendre précisément la baseline actuelle.
Identifier ses limites.
Concevoir une architecture de modèle adaptée aux données CSI/ATI.
Implémenter et tester les améliorations."""

# Statistical Extraction

class Model_V2(nn.Module):
    def __init__(self):
        super().__init__()
        self.classifier = nn.Linear(5, 5)

    def forward(self, frames, intervals):
        mean = frames.abs().mean(dim=(1, 2, 3)).mean(dim=0)
        std = frames.abs().std(dim=(1, 2, 3)).mean(dim=0)
        interval = intervals.mean().reshape(1)

        features = torch.cat((mean, std, interval))
        return self.classifier(features)

class Model_V3(nn.Module):
    def __init__(self):
        super().__init__()
        self.classifier = nn.Linear(9, 5)

    def forward(self, frames, intervals):
        # CSI feature extraction
        mean = frames.abs().mean(dim=(1, 2, 3)).mean(dim=0)
        std = frames.abs().std(dim=(1, 2, 3)).mean(dim=0)
        minimum = frames.abs().amin(dim=(1, 2, 3)).mean(dim=0)
        maximum = frames.abs().amax(dim=(1, 2, 3)).mean(dim=0)

        # ATI feature extraction
        interval = intervals.mean().reshape(1)

        # Feature aggregation
        features = torch.cat((
            mean,
            std,
            minimum,
            maximum,
            interval
        ))

        return self.classifier(features)

class Model_V4(nn.Module):
    def __init__(self):
        super().__init__()
        self.classifier = nn.Linear(15, 5)

    def forward(self, frames, intervals):
        signal = frames.abs()

        # Extraction statistique CSI
        mean = signal.mean(dim=(1, 2, 3)).mean(dim=0)
        std = signal.std(dim=(1, 2, 3)).mean(dim=0)

        minimum = signal.amin(dim=(1, 2, 3)).mean(dim=0)
        maximum = signal.amax(dim=(1, 2, 3)).mean(dim=0)

        variance = signal.var(dim=(1, 2, 3)).mean(dim=0)

        median = signal.median(dim=0).values
        median = median.median(dim=0).values
        median = median.median(dim=0).values
        median = median.median(dim=0).values
        median = median.mean(dim=0)

        q25 = torch.quantile(signal, 0.25, dim=(1, 2, 3)).mean(dim=0)
        q75 = torch.quantile(signal, 0.75, dim=(1, 2, 3)).mean(dim=0)

        # Extraction statistique ATI
        interval = intervals.mean().reshape(1)

        features = torch.cat((
            mean,
            std,
            minimum,
            maximum,
            variance,
            median,
            q25,
            q75,
            interval
        ))

        return self.classifier(features)