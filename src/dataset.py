# dataset.py
import csv
from pathlib import Path
import blosc2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

def load_sample_raw(folder: Path, identifier: str):
    """
    Load raw CSI and ATI array data from .b2 files for a given sample.

    Args:
        folder (Path): Directory containing the binary data files.
        identifier (str): Unique sample identifier.

    Returns:
        tuple: Raw CSI and ATI numpy arrays.
    """
    csi = blosc2.load_array(str(folder / f"CSI_{identifier}.b2"))
    ati = blosc2.load_array(str(folder / f"ATI_{identifier}.b2"))
    return csi, ati

class RoomSenseDataset(Dataset):
    """
    PyTorch Dataset for RoomSense headcount classification.

    Handles loading, cleaning, tensor formatting, and optional
    transformations for CSI and ATI signals.
    """

    def __init__(self, data_dir: Path, rows: list, transform=None):
        self.data_dir = Path(data_dir)
        self.rows = rows
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        identifier = row["identifier"]
        target = int(row["headcount"])

        csi_raw, ati_raw = load_sample_raw(self.data_dir, identifier)

        # --- Data Preprocessing & Cleaning ---
        # 1. Tensor reshaping and type conversion
        frames = csi_raw[:600].view(np.float32).reshape(600, 1, 3, 1024, 2).copy()
        intervals = ati_raw[:600].copy()

        # 2. Handle missing or anomalous values
        # Fix trailing interval artifact
        intervals[-1] = 0.0

        # Replace NaN or Inf values if present
        frames = np.nan_to_num(frames, nan=0.0, posinf=0.0, neginf=0.0)
        intervals = np.nan_to_num(intervals, nan=0.0, posinf=0.0, neginf=0.0)

        # 3. Convert numpy arrays to PyTorch tensors
        frames_tensor = torch.from_numpy(frames)
        intervals_tensor = torch.from_numpy(intervals)

        # 4. Apply optional data transformations / normalizations
        if self.transform is not None:
            frames_tensor, intervals_tensor = self.transform(frames_tensor, intervals_tensor)

        return frames_tensor, intervals_tensor, torch.tensor(target, dtype=torch.long)

def get_dataloaders(data_dir: Path, val_ratio=0.2, seed=0, batch_size=1, num_workers=0):
    """
    Parse metadata, filter invalid samples, and return PyTorch DataLoaders.

    Args:
        data_dir (Path): Directory containing samples.csv and .b2 files.
        val_ratio (float): Fraction of the dataset to allocate for validation.
        seed (int): Random seed for reproducible dataset splitting.
        batch_size (int): Batch size for DataLoaders.
        num_workers (int): Subprocesses used for data loading.

    Returns:
        tuple: (train_loader, val_loader) PyTorch DataLoaders.
    """
    data_dir = Path(data_dir)
    with (data_dir / "samples.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))

    # Adding temporally 
    #print(f"Rows in samples.csv: {len(rows)}")
    #print(f"Valid samples: {len(valid_rows)}")
    #print(f"Training samples: {len(train_rows)}")
    #print(f"Validation samples: {len(val_rows)}") 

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

    train_ds = RoomSenseDataset(data_dir, train_rows)
    val_ds = RoomSenseDataset(data_dir, val_rows) if val_rows else None

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers) if val_ds else None

    return train_loader, val_loader
