# Model architecture

import torch
from torch import nn


NUM_CLASSES = 5  # Headcount classes: 0, 1, 2, 3, 4


# ============================================================
# 1. HUAWEI BASELINE
# ============================================================

class HuaweiExampleModel(nn.Module):
    """
    Original baseline model provided by Huawei.

    Uses CSI components and the mean ATI interval
    with a single linear classification layer.
    """

    def __init__(self):
        super().__init__()

        self.classifier = nn.Linear(3, NUM_CLASSES)

    def forward(self, frames, intervals):
        components = frames.abs().mean(dim=(1, 2, 3)).mean(dim=0)
        interval = intervals.mean().reshape(1)

        features = torch.cat((components, interval))

        return self.classifier(features)


# ============================================================
# 2. MACHINE LEARNING
# ============================================================

# ------------------------------------------------------------
# 2.1 Statistical feature extraction
# ------------------------------------------------------------

class BasicStatisticalFeatures(nn.Module):
    """
    Extracts basic statistical features from CSI and ATI.

    Features:
        - CSI mean: 2 values (real/imaginary channels)
        - CSI standard deviation: 2 values
        - ATI mean: 1 value

    Total: 5 features.
    """

    def forward(self, frames, intervals):
        signal = frames.abs().reshape(-1, 2)

        mean = signal.mean(dim=0)
        std = signal.std(dim=0, unbiased=False)

        interval = intervals.mean().reshape(1)

        return torch.cat((mean, std, interval))


class ExtendedStatisticalFeatures(nn.Module):
    """
    Extracts extended statistical features from CSI and ATI.

    Features:
        - Mean: 2 values
        - Standard deviation: 2 values
        - Minimum: 2 values
        - Maximum: 2 values
        - ATI mean: 1 value

    Total: 9 features.
    """

    def forward(self, frames, intervals):
        signal = frames.abs().reshape(-1, 2)

        mean = signal.mean(dim=0)
        std = signal.std(dim=0, unbiased=False)
        minimum = signal.amin(dim=0)
        maximum = signal.amax(dim=0)

        interval = intervals.mean().reshape(1)

        return torch.cat((
            mean,
            std,
            minimum,
            maximum,
            interval
        ))


class RichStatisticalFeatures(nn.Module):
    """
    Extracts a richer set of statistical features.

    Features:
        - Mean: 2 values
        - Standard deviation: 2 values
        - Minimum: 2 values
        - Maximum: 2 values
        - Variance: 2 values
        - Median: 2 values
        - 25th percentile: 2 values
        - 75th percentile: 2 values
        - ATI mean: 1 value

    Total: 17 features.
    """

    def forward(self, frames, intervals):
        signal = frames.abs().reshape(-1, 2)

        mean = signal.mean(dim=0)
        std = signal.std(dim=0, unbiased=False)
        minimum = signal.amin(dim=0)
        maximum = signal.amax(dim=0)
        variance = signal.var(dim=0, unbiased=False)

        median = torch.quantile(signal, 0.50, dim=0)
        q25 = torch.quantile(signal, 0.25, dim=0)
        q75 = torch.quantile(signal, 0.75, dim=0)

        interval = intervals.mean().reshape(1)

        return torch.cat((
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


# ------------------------------------------------------------
# 2.2 Linear statistical classifiers.
# ------------------------------------------------------------

class StatisticalLinearModel(nn.Module):
    """
    Linear classifier using extracted statistical features.
    """

    def __init__(self, feature_extractor, input_size):
        super().__init__()

        self.feature_extractor = feature_extractor
        self.classifier = nn.Linear(input_size, NUM_CLASSES)

    def forward(self, frames, intervals):
        features = self.feature_extractor(frames, intervals)

        return self.classifier(features)


class BasicStatisticalModel(StatisticalLinearModel):
    """Linear classifier using 5 basic statistical features."""

    def __init__(self):
        super().__init__(
            feature_extractor=BasicStatisticalFeatures(),
            input_size=5
        )


class ExtendedStatisticalModel(StatisticalLinearModel):
    """Linear classifier using 9 statistical features."""

    def __init__(self):
        super().__init__(
            feature_extractor=ExtendedStatisticalFeatures(),
            input_size=9
        )


class RichStatisticalModel(StatisticalLinearModel):
    """Linear classifier using 17 statistical features."""

    def __init__(self):
        super().__init__(
            feature_extractor=RichStatisticalFeatures(),
            input_size=17
        )


# ============================================================
# 3. DEEP LEARNING
# ============================================================

# ------------------------------------------------------------
# 3.1 Feature-based neural networks
# ------------------------------------------------------------

class StatisticalMLP(nn.Module):
    """
    Multilayer Perceptron using statistical CSI/ATI features.

    Architecture:
        9 -> 32 -> 16 -> 5

    The model extracts statistical features before
    passing them through the neural network.
    """

    def __init__(self):
        super().__init__()

        self.feature_extractor = ExtendedStatisticalFeatures()

        self.network = nn.Sequential(
            nn.Linear(9, 32),
            nn.ReLU(),

            nn.Linear(32, 16),
            nn.ReLU(),

            nn.Linear(16, NUM_CLASSES)
        )

    def forward(self, frames, intervals):
        features = self.feature_extractor(frames, intervals)

        return self.network(features)


# ============================================================
# 4. BACKWARD COMPATIBILITY
# ============================================================

# Keep old names temporarily to avoid breaking existing scripts.

ExampleModel = HuaweiExampleModel

Model_V2 = BasicStatisticalModel
Model_V3 = ExtendedStatisticalModel
Model_V4 = RichStatisticalModel