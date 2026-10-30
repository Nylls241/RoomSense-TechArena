"""Defines the architecture of the neural network."""
"""Model definitions for the RoomSense headcount challenge."""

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