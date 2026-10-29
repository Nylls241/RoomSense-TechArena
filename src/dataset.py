from pathlib import Path

import blosc2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class RoomSenseDataset(Dataset):
    """
    Dataset PyTorch officiel pour le projet RoomSense.
    Charge les signaux CSI et ATI depuis les fichiers .b2 référencés dans samples.csv.
    """

    def __init__(
        self, csv_file: str | Path, traces_dir: str | Path, transform=None
    ):
        """
        Args:
            csv_file (str) : Chemin vers samples.csv
            traces_dir (str) : Dossier contenant les fichiers .b2
            transform (callable, optional) : Transformation à appliquer sur le tenseur CSI.
        """
        self.df = pd.read_csv(csv_file)
        self.traces_dir = Path(traces_dir)
        self.transform = transform

        complete_samples = self.df["identifier"].map(
            lambda identifier: (
                (self.traces_dir / f"CSI_{identifier}.b2").is_file()
                and (self.traces_dir / f"ATI_{identifier}.b2").is_file()
            )
        )
        self.df = self.df.loc[complete_samples].reset_index(drop=True)

        if self.df.empty:
            raise FileNotFoundError(
                f"No complete samples found in {self.traces_dir}"
            )

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        identifier = row["identifier"]
        headcount = int(row["headcount"])

        csi = blosc2.load_array(
            str(self.traces_dir / f"CSI_{identifier}.b2")
        )
        ati = blosc2.load_array(
            str(self.traces_dir / f"ATI_{identifier}.b2")
        )

        frames = csi[:600].view(np.float32).reshape(
            600, 1, 3, 1024, 2
        ).copy()
        intervals = ati[:600].copy()
        intervals[-1] = 0

        frames_tensor = torch.from_numpy(frames)
        intervals_tensor = torch.from_numpy(intervals)
        label_tensor = torch.tensor(headcount, dtype=torch.long)

        if self.transform:
            frames_tensor = self.transform(frames_tensor)

        return frames_tensor, intervals_tensor, label_tensor