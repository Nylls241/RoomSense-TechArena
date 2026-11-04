"""
processing.py - Data Processing and Feature Engineering Module for RoomSense.

Applies data engineering techniques:
- Cleaning & outlier suppression (clipping, nan-handling)
- Signal feature extraction (Amplitude, Phase)
- Subcarrier-wise Z-Score Normalization (suppresses static room path-loss)
- Pipeline transformation for CNN input
"""

import numpy as np
import torch


def stable_atan2(y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Compute atan2 without the divide-by-zero decomposition used by ONNX export."""
    eps = 1e-12
    safe_x = torch.where(
        x.abs() < eps,
        torch.where(x < 0, -eps, eps),
        x,
    )
    angle = torch.atan(y / safe_x)
    pi = torch.pi
    return torch.where(
        x < 0,
        torch.where(y >= 0, angle + pi, angle - pi),
        angle,
    )


def normalize_over_time(x: torch.Tensor, dim: int, eps: float = 1e-8) -> torch.Tensor:
    """Normalize over time after subtracting a reference frame for stability."""
    reference = x.select(dim, 0).unsqueeze(dim)
    centered = x - reference
    centered = centered - centered.mean(dim=dim, keepdim=True)
    variance = centered.square().mean(dim=dim, keepdim=True)
    std = torch.sqrt(variance.clamp_min(0.0))
    return centered / (std + eps)


class DataCleaner:
    """Handles missing values, infinite values, and signal outliers."""

    def __init__(self, clip_val: float = 100.0):
        self.clip_val = clip_val

    def __call__(self, frames: np.ndarray, intervals: np.ndarray):
        # 1. Clean missing/infinite values
        frames = np.nan_to_num(frames, nan=0.0, posinf=0.0, neginf=0.0)
        intervals = np.nan_to_num(intervals, nan=0.0, posinf=0.0, neginf=0.0)

        # 2. Clip extreme noise outliers (Wi-Fi radio bursts)
        frames = np.clip(frames, -self.clip_val, self.clip_val)

        # 3. Fix trailing interval artifact
        if len(intervals) > 0:
            intervals[-1] = 0.0

        return frames, intervals


class SignalFeatureExtractor:
    """Extracts magnitude (amplitude) and phase from complex CSI signals."""

    def __call__(self, frames_tensor: torch.Tensor):
        # frames shape: (..., 2) where last dim is [Real, Imag]
        real = frames_tensor[..., 0]
        imag = frames_tensor[..., 1]

        # Calculate Amplitude and Phase
        amplitude = torch.sqrt(real**2 + imag**2 + 1e-8)
        phase = stable_atan2(imag, real)

        return amplitude, phase


class SubcarrierNormalizer:
    """
    Subcarrier-wise Z-Score Normalization.
    Standardizes signal along the time dimension for each subcarrier & antenna,
    removing static room path-loss signatures.
    """

    def __init__(self, eps: float = 1e-8):
        self.eps = eps

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """
        Normalizes along the time dimension (Frames) to eliminate static room attenuation.
        """
        if x.ndim == 3:
            return normalize_over_time(x, dim=1, eps=self.eps)
        elif x.ndim == 4:
            return normalize_over_time(x, dim=1, eps=self.eps)
        elif x.ndim == 5:
            return normalize_over_time(x, dim=0, eps=self.eps)
        else:
            return normalize_over_time(x, dim=-2, eps=self.eps)


class DataPipelineTransform:
    """
    Main transformation pipeline combining Feature Extraction and Subcarrier Z-Score Normalization.
    """

    def __init__(self, normalize_subcarriers: bool = True, eps: float = 1e-8):
        self.extractor = SignalFeatureExtractor()
        self.normalizer = SubcarrierNormalizer(eps=eps) if normalize_subcarriers else None

    def __call__(self, frames_tensor: torch.Tensor, intervals_tensor: torch.Tensor = None):
        # 1. Extract Amplitude and Phase if input is complex (last dim=2)
        if frames_tensor.ndim >= 2 and frames_tensor.shape[-1] == 2:
            amplitude, phase = self.extractor(frames_tensor)
            x = torch.stack([amplitude, phase], dim=0).squeeze(2)
        else:
            x = frames_tensor

        # 2. Subcarrier-wise Normalization
        if self.normalizer is not None:
            x = self.normalizer(x)

        if x.ndim == 4:
            features, frames, receivers, subcarriers = x.shape
            x = x.permute(0, 2, 1, 3).reshape(
                features * receivers,
                frames,
                subcarriers,
            )

        if intervals_tensor is not None:
            return x, intervals_tensor
        return x
