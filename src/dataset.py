# dataset.py
"""Metadata loading, PyTorch Dataset, and loaders for RoomSense samples."""

import csv
from collections import Counter
from pathlib import Path
from typing import Callable, Mapping, Sequence

import blosc2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

try:
    from .processing import DataCleaner
    from .splits import get_group_stratified_splits
except ImportError:
    from processing import DataCleaner
    from splits import get_group_stratified_splits


def read_sample_rows(data_dir: Path) -> list[dict[str, str]]:
    """Read metadata rows from samples.csv."""
    metadata_path = Path(data_dir) / "samples.csv"
    with metadata_path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def filter_rows_with_data(
    data_dir: Path,
    rows: Sequence[Mapping[str, str]],
) -> tuple[list[dict[str, str]], dict[str, list[str]]]:
    """Keep rows with both CSI and ATI files and report missing files."""
    data_dir = Path(data_dir)
    valid_rows = []
    missing_csi = []
    missing_ati = []

    for source_row in rows:
        row = dict(source_row)
        identifier = row["identifier"]
        csi_exists = (data_dir / f"CSI_{identifier}.b2").is_file()
        ati_exists = (data_dir / f"ATI_{identifier}.b2").is_file()
        if not csi_exists:
            missing_csi.append(identifier)
        if not ati_exists:
            missing_ati.append(identifier)
        if csi_exists and ati_exists:
            valid_rows.append(row)

    if not valid_rows:
        raise FileNotFoundError(f"No complete samples found in {data_dir}")
    return valid_rows, {"csi": missing_csi, "ati": missing_ati}


def class_distribution(
    rows: Sequence[Mapping[str, str]],
) -> dict[int, int]:
    """Count samples by headcount, including missing classes."""
    counts = Counter(int(row["headcount"]) for row in rows)
    return {class_id: counts[class_id] for class_id in range(5)}


def load_sample_raw(folder: Path, identifier: str) -> tuple[np.ndarray, np.ndarray]:
    """Load raw CSI and ATI arrays for one sample."""
    folder = Path(folder)
    csi = blosc2.load_array(str(folder / f"CSI_{identifier}.b2"))
    ati = blosc2.load_array(str(folder / f"ATI_{identifier}.b2"))
    return csi, ati


class RoomSenseDataset(Dataset):
    """Load and transform 600 frames for labelled and pseudo-labelled samples."""

    def __init__(
        self,
        data_dir: Path,
        rows: Sequence[Mapping[str, str]],
        transform: Callable | None = None,
    ):
        self.data_dir = Path(data_dir)
        self.rows = [dict(row) for row in rows]
        self.cleaner = DataCleaner()
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(
        self,
        idx: int,
    ) -> tuple[torch.Tensor, ...]:
        row = self.rows[idx]
        identifier = row["identifier"]
        target = torch.tensor(int(row["headcount"]), dtype=torch.long)

        # 1. Utilisation du dossier surchargé si présent (pour les pseudo-labels dans data/unlabeled)
        sample_dir = Path(row.get("data_dir_override", self.data_dir))

        # 2. Fenêtrage dynamique (window_index = 0 par défaut pour les échantillons supervisés)
        window_index = int(row.get("window_index", 0))
        start_frame = window_index * 600
        end_frame = start_frame + 600

        # Chargement depuis le répertoire approprié (sample_dir)
        csi_raw, ati_raw = load_sample_raw(sample_dir, identifier)

        if csi_raw.shape[0] < end_frame or ati_raw.shape[0] < end_frame:
            raise ValueError(
                f"Sample {identifier} must contain at least {end_frame} CSI and ATI "
                f"frames for window {window_index}; found {csi_raw.shape[0]} CSI and {ati_raw.shape[0]} ATI"
            )

        # Extraction de la tranche de 600 frames
        frames = csi_raw[start_frame:end_frame].view(np.float32).reshape(
            600,
            1,
            3,
            1024,
            2,
        ).copy()
        intervals = ati_raw[start_frame:end_frame].copy()

        frames, intervals = self.cleaner(frames, intervals)
        frames_tensor = torch.from_numpy(frames)
        intervals_tensor = torch.from_numpy(intervals)

        if self.transform is not None:
            amplitude, phase, intervals_tensor = self.transform(
                frames_tensor,
                intervals_tensor,
            )
            return amplitude, phase, intervals_tensor, target

        return frames_tensor, intervals_tensor, target


def _make_loader(
    data_dir: Path,
    rows: list[dict[str, str]],
    batch_size: int,
    num_workers: int,
    transform: Callable | None,
    shuffle: bool,
    seed: int,
) -> DataLoader:
    dataset = RoomSenseDataset(data_dir, rows, transform=transform)
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        generator=generator,
    )


def get_cross_validation_loaders(
    data_dir: Path,
    fold_index: int,
    n_splits: int = 3,
    seed: int = 0,
    batch_size: int = 1,
    num_workers: int = 0,
    transform: Callable | None = None,
) -> tuple[DataLoader, DataLoader]:
    """Build train and validation loaders for one room-grouped fold."""
    data_dir = Path(data_dir)
    rows, missing = filter_rows_with_data(data_dir, read_sample_rows(data_dir))
    if not 0 <= fold_index < n_splits:
        raise ValueError(f"fold_index must be between 0 and {n_splits - 1}")

    splits = get_group_stratified_splits(rows, n_splits=n_splits, seed=seed)
    train_indices, validation_indices = splits[fold_index]
    train_rows = [rows[index] for index in train_indices]
    validation_rows = [rows[index] for index in validation_indices]

    print(
        f"[Data] Valid={len(rows)} | missing CSI={len(missing['csi'])} | "
        f"missing ATI={len(missing['ati'])}"
    )
    print(
        f"[Fold {fold_index + 1}/{n_splits}] "
        f"train={len(train_rows)} {class_distribution(train_rows)} | "
        f"validation={len(validation_rows)} "
        f"{class_distribution(validation_rows)}"
    )

    train_loader = _make_loader(
        data_dir,
        train_rows,
        batch_size,
        num_workers,
        transform,
        True,
        seed + fold_index,
    )
    validation_loader = _make_loader(
        data_dir,
        validation_rows,
        batch_size,
        num_workers,
        transform,
        False,
        seed,
    )
    return train_loader, validation_loader


def get_full_training_loader(
    data_dir: Path,
    seed: int = 0,
    batch_size: int = 1,
    num_workers: int = 0,
    transform: Callable | None = None,
) -> DataLoader:
    """Build a shuffled loader from all complete labelled samples."""
    data_dir = Path(data_dir)
    rows, missing = filter_rows_with_data(data_dir, read_sample_rows(data_dir))
    print(
        f"[Data] Full training={len(rows)} {class_distribution(rows)} | "
        f"missing CSI={len(missing['csi'])} | missing ATI={len(missing['ati'])}"
    )
    return _make_loader(
        data_dir,
        rows,
        batch_size,
        num_workers,
        transform,
        True,
        seed,
    )