# dataset.py
import csv
from pathlib import Path
import blosc2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from processing import DataCleaner, DataPipelineTransform

def load_sample_raw(folder: Path, identifier: str):
    """
    Load raw CSI and ATI array data from .b2 files for a given sample.
    """
    csi = blosc2.load_array(str(folder / f"CSI_{identifier}.b2"))
    ati = blosc2.load_array(str(folder / f"ATI_{identifier}.b2"))
    return csi, ati

class RoomSenseDataset(Dataset):
    """
    PyTorch Dataset for RoomSense headcount classification.
    Delegates signal cleaning and transformations to processing.py.
    """

    def __init__(self, data_dir: Path, rows: list, transform: DataPipelineTransform = None):
        self.data_dir = Path(data_dir)
        self.rows = rows
        self.cleaner = DataCleaner()
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        identifier = row["identifier"]
        target = int(row["headcount"])

        csi_raw, ati_raw = load_sample_raw(self.data_dir, identifier)

        # --- Reshaping & Formatting ---
        frames = csi_raw[:600].view(np.float32).reshape(600, 1, 3, 1024, 2).copy()
        intervals = ati_raw[:600].copy()

        # --- 1. Data Cleaning (via processing.py) ---
        frames, intervals = self.cleaner(frames, intervals)

        # Convert to PyTorch Tensors
        frames_tensor = torch.from_numpy(frames)
        intervals_tensor = torch.from_numpy(intervals)

        # --- 2. Transformations / Normalization / PCA (via processing.py) ---
        if self.transform is not None:
            amplitude, phase, intervals_tensor = self.transform(frames_tensor, intervals_tensor)
            return amplitude, phase, intervals_tensor, torch.tensor(target, dtype=torch.long)

        return frames_tensor, intervals_tensor, torch.tensor(target, dtype=torch.long)

def get_dataloaders(data_dir: Path, val_ratio=0.2, seed=0, batch_size=1, num_workers=0, transform=None):
    """
    Parse metadata, filter invalid samples, and return PyTorch DataLoaders.
    """
    data_dir = Path(data_dir)
    with (data_dir / "samples.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))

    # Metadata filtering: verify that both CSI and ATI files exist
    valid_rows = [
        row for row in rows
        if (data_dir / f"CSI_{row['identifier']}.b2").exists()
        and (data_dir / f"ATI_{row['identifier']}.b2").exists()
    ]

    if not valid_rows:
        raise FileNotFoundError(f"No complete samples found in {data_dir}")

    # Reproducible random train/validation split
    rng = np.random.default_rng(seed)
    rng.shuffle(valid_rows)

    if len(valid_rows) > 1:
        val_count = max(1, int(len(valid_rows) * val_ratio))
        val_rows = valid_rows[:val_count]
        train_rows = valid_rows[val_count:]
    else:
        train_rows = valid_rows
        val_rows = []

    # Display dataset statistics
    print(f"Rows in samples.csv: {len(rows)}")
    print(f"Valid samples: {len(valid_rows)}")
    print(f"Training samples: {len(train_rows)}")
    print(f"Validation samples: {len(val_rows)}")

    train_ds = RoomSenseDataset(data_dir, train_rows, transform=transform)
    val_ds = RoomSenseDataset(data_dir, val_rows, transform=transform) if val_rows else None

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers) if val_ds else None

    return train_loader, val_loader