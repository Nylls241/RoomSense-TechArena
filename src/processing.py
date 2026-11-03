# processing.py
"""
Data Processing and Feature Engineering Module for RoomSense.

Applies data engineering techniques:
- Cleaning & outlier suppression (clipping, nan-handling)
- Normalization (Standard Z-Score & MinMax)
- Dimensionality reduction via PCA (Analyse en Composantes Principales)
- Signal feature extraction (Amplitude, Phase, Spatial Mean)
"""

import numpy as np
import torch


class DataCleaner:
    """Handles missing values, infinite values, and signal outliers."""

    def __init__(self, clip_val=100.0):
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
        # frames shape: (600, 1, 3, 1024, 2)
        real = frames_tensor[..., 0]
        imag = frames_tensor[..., 1]

        # Calculate Amplitude and Phase
        amplitude = torch.sqrt(real**2 + imag**2)
        phase = torch.atan2(imag, real)

        return amplitude, phase


class PCAReducer:
    """
    Principal Component Analysis (PCA) for wireless subcarrier dimension reduction.
    Reduces 1024 highly correlated subcarriers to k principal axes.
    """

    def __init__(self, n_components: int = 32):
        self.n_components = n_components
        self.mean = None
        self.components = None

    def fit(self, X: np.ndarray):
        """
        Fit PCA on centered amplitude data.
        X shape: (N_samples * time_steps, 1024)
        """
        self.mean = np.mean(X, axis=0)
        X_centered = X - self.mean

        # Singular Value Decomposition (SVD)
        _, _, Vt = np.linalg.svd(X_centered, full_matrices=False)
        self.components = Vt[: self.n_components].T

    def transform(self, X: torch.Tensor) -> torch.Tensor:
        """Projects subcarriers onto principal component axes."""
        if self.components is None:
            return X
        device = X.device
        mean_t = torch.tensor(self.mean, dtype=torch.float32, device=device)
        comp_t = torch.tensor(self.components, dtype=torch.float32, device=device)

        centered = X - mean_t
        return torch.matmul(centered, comp_t)


class DataPipelineTransform:
    """
    Main transformation pipeline combining normalization,
    feature extraction, and optional PCA.
    """

    def __init__(self, mean=None, std=None, pca_reducer: PCAReducer = None):
        self.mean = mean
        self.std = std
        self.pca_reducer = pca_reducer
        self.extractor = SignalFeatureExtractor()

    def __call__(self, frames_tensor: torch.Tensor, intervals_tensor: torch.Tensor):
        # 1. Z-Score Normalization
        if self.mean is not None and self.std is not None:
            frames_tensor = (frames_tensor - self.mean) / (self.std + 1e-8)

        # 2. Extract Amplitude and Phase
        amplitude, phase = self.extractor(frames_tensor)

        # 3. Apply PCA Reduction on 1024 subcarriers if PCA is fitted
        if self.pca_reducer is not None and self.pca_reducer.components is not None:
            amplitude = self.pca_reducer.transform(amplitude)

        return amplitude, phase, intervals_tensor