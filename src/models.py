import torch
import torch.nn as nn
import torch.nn.functional as F

from .processing import normalize_over_time, stable_atan2

class RoomSenseCNN(nn.Module):
    """
    CNN 2D léger pour la classification d'occupation (0 à 4 personnes) à partir de signaux CSI.
    Prend en entrée des cartes spatio-temporelles de forme (Batch, in_channels, 600_frames, 1024_subcarriers).
    Conçu pour respecter les contraintes d'inférence ONNX (< 0.7s CPU et < 100 Mo).
    """

    def __init__(self, in_channels: int = 6, num_classes: int = 5):
        super().__init__()

        # Bloc 1: Réduction initiale d'échelle spatio-temporelle
        self.conv1 = nn.Conv2d(in_channels, 16, kernel_size=(3, 5), stride=(2, 2), padding=(1, 2))
        self.bn1 = nn.BatchNorm2d(16)
        self.pool1 = nn.MaxPool2d(kernel_size=(2, 2))

        # Bloc 2: Extraction des variations fréquences/temps
        self.conv2 = nn.Conv2d(16, 32, kernel_size=(3, 3), stride=(2, 2), padding=(1, 1))
        self.bn2 = nn.BatchNorm2d(32)
        self.pool2 = nn.MaxPool2d(kernel_size=(2, 2))

        # Bloc 3: Extraction de caractéristiques de haut niveau
        self.conv3 = nn.Conv2d(32, 64, kernel_size=(3, 3), stride=(2, 2), padding=(1, 1))
        self.bn3 = nn.BatchNorm2d(64)

        # Global Pooling pour garantir l'invariance aux variations de longueur
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))

        # Tête de classification (classes 0, 1, 2, 3, 4 personnes)
        self.fc = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, num_classes)
        )

    def forward(self, frames, intervals=None):
        """
        frames: Tenseur de forme (Batch, Channels, 600, 1024) ou (Batch, 600, 3, 1024, 2)
        intervals: Ignoré ou facultatif (aligné sur les signatures PyTorch du projet)
        """
        # Auto-reformatage si l'entrée est au format brut 5D
        if frames.ndim == 5:
            b, t, rx, s, ri = frames.shape
            frames = frames.permute(0, 2, 4, 1, 3).reshape(b, rx * ri, t, s)

        x = F.relu(self.bn1(self.conv1(frames)))
        x = self.pool1(x)

        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool2(x)

        x = F.relu(self.bn3(self.conv3(x)))
        x = self.global_pool(x)

        x = torch.flatten(x, 1)
        out = self.fc(x)
        return out


class RoomSenseSubmissionModel(nn.Module):
    """Adapt raw CSI/ATI inputs from the challenge interface to the trained CNN."""

    def __init__(self, cnn: RoomSenseCNN):
        super().__init__()
        self.cnn = cnn

    def forward(self, frames, intervals):
        frames = torch.nan_to_num(
            frames,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        ).clamp(-100.0, 100.0)
        intervals = torch.nan_to_num(
            intervals,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )

        real = frames[..., 0].squeeze(1)
        imag = frames[..., 1].squeeze(1)
        amplitude = torch.sqrt(real**2 + imag**2 + 1e-8)
        phase = stable_atan2(imag, real)
        phase = torch.nan_to_num(phase, nan=0.0, posinf=0.0, neginf=0.0)
        features = torch.stack((amplitude, phase), dim=0)

        features = normalize_over_time(features, dim=1)
        features = features.permute(0, 2, 1, 3).reshape(1, 6, 600, 1024)

        logits = self.cnn(features)

        # Keep ATI as a required ONNX input; the trained CNN currently uses CSI only.
        return (logits + intervals.sum() * 0.0).squeeze(0)


# Conservation des anciens modèles pour comparaison & rétrocompatibilité
class Model_V4(nn.Module):
    """Ancienne baseline à agrégation statistique."""
    def __init__(self, num_classes: int = 5):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(10, 32),
            nn.ReLU(),
            nn.Linear(32, num_classes)
        )

    def forward(self, frames, intervals=None):
        if frames.ndim > 2:
            x_abs = frames.abs() if torch.is_complex(frames) else frames
            mean_val = x_abs.mean(dim=[-2, -1]).view(frames.size(0), -1)
            std_val = x_abs.std(dim=[-2, -1]).view(frames.size(0), -1)
            if mean_val.shape[1] < 5:
                mean_val = mean_val.repeat(1, 5)[:, :5]
                std_val = std_val.repeat(1, 5)[:, :5]
            x = torch.cat([mean_val[:, :5], std_val[:, :5]], dim=1)
        else:
            x = frames
        return self.fc(x)
