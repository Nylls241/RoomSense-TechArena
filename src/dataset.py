import csv
from pathlib import Path
import blosc2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from .processing import DataCleaner, DataPipelineTransform
from .split import get_room_splits


def load_sample_raw(folder: Path, identifier: str):
    """
    Charge les tableaux bruts CSI et ATI à partir des fichiers .b2.
    """
    csi = blosc2.load_array(str(folder / f"CSI_{identifier}.b2"))
    ati = blosc2.load_array(str(folder / f"ATI_{identifier}.b2"))
    return csi, ati


class RoomSenseDataset(Dataset):
    """
    PyTorch Dataset pour la classification d'occupation RoomSense.
    Formate le signal CSI en tenseur multi-canaux adapté aux architectures CNN.
    """

    def __init__(self, data_dir: Path, rows: list, transform: DataPipelineTransform = None, format_for_cnn: bool = True):
        self.data_dir = Path(data_dir)
        self.rows = rows
        self.cleaner = DataCleaner()
        self.transform = transform
        self.format_for_cnn = format_for_cnn

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        identifier = row["identifier"]
        target = int(row["headcount"])

        # 1. Chargement brut du fichier .b2
        csi_raw, ati_raw = load_sample_raw(self.data_dir, identifier)

        # 2. Reshaping initial: (600, 1, 3, 1024, 2) -> (Frames, Tx, Rx, Subcarriers, Real/Imag)
        frames = csi_raw[:600].view(np.float32).reshape(600, 1, 3, 1024, 2).copy()
        intervals = ati_raw[:600].copy()

        # 3. Nettoyage des valeurs aberrantes / NaN / ATI
        frames, intervals = self.cleaner(frames, intervals)

        # Conversion en Tenseurs PyTorch
        frames_tensor = torch.from_numpy(frames)       # (600, 1, 3, 1024, 2)
        intervals_tensor = torch.from_numpy(intervals) # (600,)

        # 4. Transformations & Réorganisation des canaux pour le CNN
        if self.transform is not None:
            res = self.transform(frames_tensor, intervals_tensor)
            if isinstance(res, tuple) and len(res) >= 2:
                x_tensor, intervals_tensor = res[0], res[1]
            else:
                x_tensor = res
        else:
            # Sans transform: permute (Tx=1 retiré, Rx=3, Real/Imag=2) -> 6 canaux (6, 600, 1024)
            # Shape finale: (Channels=6, Frames=600, Subcarriers=1024)
            x_tensor = frames_tensor.squeeze(1).permute(1, 3, 0, 2).reshape(6, 600, 1024)

        # Si x_tensor est sous forme (2, 600, 3, 1024), on fusionne les dimensions pour obtenir (6, 600, 1024)
        if self.format_for_cnn and x_tensor.ndim == 4:
            c1, t, c2, s = x_tensor.shape
            x_tensor = x_tensor.view(c1 * c2, t, s)

        target_tensor = torch.tensor(target, dtype=torch.long)

        # Toujours retourner un tuple de 3 éléments
        return x_tensor, intervals_tensor, target_tensor


def get_dataloaders(
    data_dir: Path,
    n_splits: int = 3,
    fold_index: int | None = 0,
    seed: int = 0,
    batch_size: int = 4,
    num_workers: int = 0,
    transform=None,
    format_for_cnn: bool = True,
):
    """
    Charge les métadonnées, filtre les échantillons valides et retourne les DataLoaders
    groupés par pièce (Cross-Validation Cross-Room).
    """
    data_dir = Path(data_dir)
    with (data_dir / "samples.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))

    # Filtrage des échantillons valides
    valid_rows = [
        row for row in rows
        if (data_dir / f"CSI_{row['identifier']}.b2").exists()
        and (data_dir / f"ATI_{row['identifier']}.b2").exists()
    ]

    if not valid_rows:
        raise FileNotFoundError(f"Aucun échantillon complet trouvé dans {data_dir}")

    # Split par pièce
    if fold_index is None:
        train_rows = valid_rows
        val_rows = []
    else:
        splits = get_room_splits(valid_rows, n_splits=n_splits)
        if not 0 <= fold_index < n_splits:
            raise ValueError(f"fold_index doit être compris entre 0 et {n_splits - 1}")
        train_indices, val_indices = splits[fold_index]
        train_rows = [valid_rows[i] for i in train_indices]
        val_rows = [valid_rows[i] for i in val_indices]

    print(f"[DataLoader] Valides: {len(valid_rows)} | Train: {len(train_rows)} | Val: {len(val_rows)}")

    train_ds = RoomSenseDataset(data_dir, train_rows, transform=transform, format_for_cnn=format_for_cnn)
    val_ds = RoomSenseDataset(data_dir, val_rows, transform=transform, format_for_cnn=format_for_cnn) if val_rows else None

    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        generator=generator,
    )
    val_loader = (
        DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
        )
        if val_ds
        else None
    )

    return train_loader, val_loader
