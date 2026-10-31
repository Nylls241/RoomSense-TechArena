import csv
from pathlib import Path

import blosc2
import numpy as np
import torch
from torch.utils.data import Dataset


class RoomSenseDataset(Dataset):
    """Dataset PyTorch pour le projet RoomSense (dépendances strictes : torch, numpy, blosc2)."""

    def __init__(
        self, csv_file: str | Path, traces_dir: str | Path, transform=None
    ):
        self.traces_dir = Path(traces_dir)
        self.transform = transform
        self.samples = []

     
        with Path(csv_file).open(mode="r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                identifier = row["identifier"]
                csi_path = self.traces_dir / f"CSI_{identifier}.b2"
                ati_path = self.traces_dir / f"ATI_{identifier}.b2"

                # Keep only complete samples
                if csi_path.is_file() and ati_path.is_file():
                    self.samples.append(
                        {
                            "identifier": identifier,
                            "headcount": int(row["headcount"]),
                        }
                    )

        if not self.samples:
            raise FileNotFoundError(
                f"No complete samples found in {self.traces_dir}"
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        sample = self.samples[idx]
        identifier = sample["identifier"]
        headcount = sample["headcount"]

        # Loading arrays with blosc2
        csi = blosc2.load_array(str(self.traces_dir / f"CSI_{identifier}.b2"))
        ati = blosc2.load_array(str(self.traces_dir / f"ATI_{identifier}.b2"))

        # Shaping arrays as required by baseline
        frames = (
            csi[:600]
            .view(np.float32)
            .reshape(600, 1, 3, 1024, 2)
            .copy()
        )
        intervals = ati[:600].copy()
        intervals[-1] = 0

        # Tensor conversion
        frames_tensor = torch.from_numpy(frames)
        intervals_tensor = torch.from_numpy(intervals)
        label_tensor = torch.tensor(headcount, dtype=torch.long)

        if self.transform:
            frames_tensor = self.transform(frames_tensor)

        return frames_tensor, intervals_tensor, label_tensor