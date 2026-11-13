"""Deterministic unlabeled-window loader for clustering experiments."""

from pathlib import Path
from typing import Callable, Mapping

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

try:
    from .dataset import (
        filter_rows_with_data,
        load_sample_raw,
        read_sample_rows,
    )
    from .processing import DataCleaner, DataPipelineTransform
except ImportError:
    from dataset import filter_rows_with_data, load_sample_raw, read_sample_rows
    from processing import DataCleaner, DataPipelineTransform

FRAME_COUNT = 600
FRAME_STRIDE = 600
EXPECTED_FRAME_COUNT = 12_000


def _read_unlabeled_rows(data_dir: Path) -> list[dict[str, str]]:
    rows = read_sample_rows(data_dir)
    if not rows:
        raise FileNotFoundError(f"No unlabeled metadata rows found in {data_dir}")
    if "headcount" not in rows[0]:
        raise ValueError(f"Unlabeled metadata must include headcount in {data_dir}")

    invalid_rows = [
        row["identifier"]
        for row in rows
        if row["headcount"].strip().casefold() != "unlabeled"
    ]
    if invalid_rows:
        raise ValueError(
            "Expected headcount='unlabeled' for every row in the clustering "
            f"dataset; invalid identifiers: {invalid_rows[:5]}"
        )
    return rows


class UnlabeledWindowDataset(Dataset):
    """Stream all complete non-overlapping windows from unlabeled traces."""

    def __init__(
        self,
        data_dir: Path,
        rows: list[dict[str, str]],
        transform: Callable | None = None,
    ):
        self.data_dir = Path(data_dir)
        self.rows = [dict(row) for row in rows]
        self.cleaner = DataCleaner()
        self.transform = transform or DataPipelineTransform()
        self.windows_per_trace = EXPECTED_FRAME_COUNT // FRAME_STRIDE
        self.window_indices = [
            (row_index, window_index)
            for row_index in range(len(self.rows))
            for window_index in range(self.windows_per_trace)
        ]
        self._cached_identifier: str | None = None
        self._cached_csi: np.ndarray | None = None
        self._cached_ati: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.window_indices)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str | int]:
        row_index, window_index = self.window_indices[index]
        row = self.rows[row_index]
        identifier = row["identifier"]

        if identifier != self._cached_identifier:
            self._cached_csi, self._cached_ati = load_sample_raw(
                self.data_dir,
                identifier,
            )
            self._cached_identifier = identifier

        start = window_index * FRAME_STRIDE
        end = start + FRAME_COUNT
        if self._cached_csi is None or self._cached_ati is None:
            raise RuntimeError(f"Failed to load CSI/ATI arrays for {identifier}")
        if self._cached_csi.shape[0] < end or self._cached_ati.shape[0] < end:
            raise ValueError(
                f"Sample {identifier} must contain at least {end} CSI and ATI "
                f"frames for window {window_index}; found "
                f"{self._cached_csi.shape[0]} CSI and "
                f"{self._cached_ati.shape[0]} ATI frames"
            )

        frames = self._cached_csi[start:end].view(np.float32).reshape(
            FRAME_COUNT,
            1,
            3,
            1024,
            2,
        ).copy()
        intervals = self._cached_ati[start:end].copy()
        frames, intervals = self.cleaner(frames, intervals)
        amplitude, phase, _ = self.transform(
            torch.from_numpy(frames),
            torch.from_numpy(intervals),
        )
        features = torch.stack((amplitude, phase), dim=0).contiguous()
        expected_shape = (2, FRAME_COUNT, 1, 3, 1024)
        if tuple(features.shape) != expected_shape:
            raise ValueError(
                f"Expected amplitude/phase shape {expected_shape}, "
                f"got {tuple(features.shape)}"
            )
        if not torch.isfinite(features).all():
            raise ValueError(
                f"Non-finite amplitude/phase features in sample {identifier}, "
                f"window {window_index}"
            )

        return {
            "features": features,
            "sample_id": identifier,
            "window_index": window_index,
            "layout": row.get("layout", ""),
            "room": row.get("room", ""),
            "acquisition": row.get("acquisition", ""),
        }


def get_unlabeled_clustering_loader(
    data_dir: Path,
    batch_size: int = 1,
    num_workers: int = 0,
    transform: Callable | None = None,
) -> DataLoader:
    """Build an ordered loader over U; labels are not included in its batches."""
    data_dir = Path(data_dir)
    valid_rows, missing = filter_rows_with_data(
        data_dir,
        _read_unlabeled_rows(data_dir),
    )
    dataset = UnlabeledWindowDataset(
        data_dir,
        valid_rows,
        transform=transform,
    )
    print(
        f"[Clustering U] traces={len(valid_rows)} | "
        f"windows={len(dataset)} | missing CSI={len(missing['csi'])} | "
        f"missing ATI={len(missing['ati'])} | "
        f"windows/trace={dataset.windows_per_trace}"
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
