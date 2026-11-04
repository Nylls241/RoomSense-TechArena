# dataset.py
import csv
from pathlib import Path
import blosc2
import numpy as np
from collections import Counter, defaultdict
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
    """valid_rows = [
        row for row in rows
        if (data_dir / f"CSI_{row['identifier']}.b2").exists()
        and (data_dir / f"ATI_{row['identifier']}.b2").exists()
    ]

    if not valid_rows:
        raise FileNotFoundError(f"No complete samples found in {data_dir}")"""

    # Check which CSI and ATI files are missing
    valid_rows = []
    missing_csi = []
    missing_ati = []

    for row in rows:
        identifier = row["identifier"]

        csi_path = data_dir / f"CSI_{identifier}.b2"
        ati_path = data_dir / f"ATI_{identifier}.b2"

        if not csi_path.exists():
            missing_csi.append(identifier)

        if not ati_path.exists():
            missing_ati.append(identifier)

        if csi_path.exists() and ati_path.exists():
            valid_rows.append(row)

    print(f"Total rows: {len(rows)}")
    print(f"Valid samples: {len(valid_rows)}")
    print(f"Missing CSI files: {len(missing_csi)}")
    print(f"Missing ATI files: {len(missing_ati)}")

    print("Identifiers with missing CSI:", missing_csi)
    print("Identifiers with missing ATI:", missing_ati)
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
    

    class_distribution = Counter(
        int(row["headcount"]) for row in valid_rows
    )

    print("\nClass distribution:")
    for headcount in range(5):
        print(f"{headcount} occupant(s): {class_distribution[headcount]}")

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

def get_dataloaders_by_room(
    data_dir: Path,
    test_rooms: list = None,
    val_rooms: list = None,
    seed: int = 0,
    batch_size: int = 1,
    num_workers: int = 0,
    transform=None,
):
    """
    Parse metadata, filter invalid samples, and split data into isolated 
    Train, Validation, and Test sets based on room/layout.

    Args:
        data_dir (Path): Path to the labeled dataset directory.
        test_rooms (list, optional): Explicit list of room identifiers for testing.
        val_rooms (list, optional): Explicit list of room identifiers for validation.
        seed (int): Seed for reproducible random room splitting.
        batch_size (int): Batch size for data loaders.
        num_workers (int): Number of worker subprocesses for data loading.
        transform (callable, optional): Signal transformation pipeline.

    Returns:
        tuple: (train_loader, val_loader, test_loader)
    """
    data_dir = Path(data_dir)
    with (data_dir / "samples.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))

    # 1. Filter valid samples with existing CSI and ATI files
    valid_rows = []
    for row in rows:
        identifier = row["identifier"]
        if (data_dir / f"CSI_{identifier}.b2").exists() and (data_dir / f"ATI_{identifier}.b2").exists():
            valid_rows.append(row)

    # 2. Group samples by room (or layout)
    rooms_map = defaultdict(list)
    for row in valid_rows:
        room_id = row.get("room", row.get("layout", "unknown"))
        rooms_map[room_id].append(row)

    all_rooms = sorted(list(rooms_map.keys()))
    print(f"Detected rooms ({len(all_rooms)}): {all_rooms}")

    # 3. Assign rooms to Train / Val / Test sets
    if test_rooms is None or val_rooms is None:
        rng = np.random.default_rng(seed)
        shuffled_rooms = all_rooms.copy()
        rng.shuffle(shuffled_rooms)

        if len(shuffled_rooms) >= 3:
            test_rooms = [shuffled_rooms[0]]
            val_rooms = [shuffled_rooms[1]]
            train_rooms = shuffled_rooms[2:]
        else:
            val_rooms = [shuffled_rooms[0]]
            test_rooms = []
            train_rooms = shuffled_rooms[1:] if len(shuffled_rooms) > 1 else shuffled_rooms
    else:
        train_rooms = [r for r in all_rooms if r not in val_rooms and r not in test_rooms]

    # 4. Reconstruct sample lists
    train_rows = [row for r in train_rooms for row in rooms_map[r]]
    val_rows = [row for r in val_rooms for row in rooms_map[r]]
    test_rows = [row for r in test_rooms for row in rooms_map[r]]

    # 5. Print summary and class distribution
    print("\n--- Split Breakdown by Room ---")
    print(f"Train rooms: {train_rooms} ({len(train_rows)} samples)")
    print(f"Val rooms  : {val_rooms} ({len(val_rows)} samples)")
    print(f"Test rooms : {test_rooms} ({len(test_rows)} samples)")

    print("\nTraining class distribution:")
    train_dist = Counter(int(r["headcount"]) for r in train_rows)
    for k in range(5):
        print(f"  {k} occupant(s): {train_dist[k]}")

    # 6. Instantiate Datasets and DataLoaders
    train_ds = RoomSenseDataset(data_dir, train_rows, transform=transform)
    val_ds = RoomSenseDataset(data_dir, val_rows, transform=transform) if val_rows else None
    test_ds = RoomSenseDataset(data_dir, test_rows, transform=transform) if test_rows else None

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers) if val_ds else None
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers) if test_ds else None

    return train_loader, val_loader, test_loader