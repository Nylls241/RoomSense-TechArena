"""
train.py - Script principal d'entraînement et de validation pour RoomSense.
"""

from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

from .dataset import get_dataloaders
from .models import RoomSenseCNN
from .processing import DataPipelineTransform


def train_one_epoch(model, loader, criterion, optimizer, device):
    """
    Exécute une époque d'entraînement.
    """
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for x_batch, intervals_batch, y_batch in loader:
        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)

        optimizer.zero_grad()
        outputs = model(x_batch, intervals_batch)
        loss = criterion(outputs, y_batch)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * y_batch.size(0)
        preds = torch.argmax(outputs, dim=1)
        correct += (preds == y_batch).sum().item()
        total += y_batch.size(0)

    epoch_loss = running_loss / max(total, 1)
    epoch_acc = correct / max(total, 1)
    return epoch_loss, epoch_acc


def evaluate(model, loader, criterion, device):
    """
    Évalue le modèle sur le jeu de validation (Loss, Accuracy, MAE).
    """
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    abs_errors = []

    with torch.no_grad():
        for x_batch, intervals_batch, y_batch in loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)

            outputs = model(x_batch, intervals_batch)
            loss = criterion(outputs, y_batch)

            running_loss += loss.item() * y_batch.size(0)
            preds = torch.argmax(outputs, dim=1)
            correct += (preds == y_batch).sum().item()
            total += y_batch.size(0)

            # Calcul de l'erreur absolue moyenne (MAE) sur le nombre de personnes (0 à 4)
            abs_errors.extend(torch.abs(preds - y_batch).cpu().numpy())

    val_loss = running_loss / max(total, 1)
    val_acc = correct / max(total, 1)
    val_mae = float(np.mean(abs_errors)) if abs_errors else 0.0
    return val_loss, val_acc, val_mae


def run_cross_validation(
    data_dir: Path,
    n_splits: int = 3,
    epochs: int = 15,
    lr: float = 1e-3,
    batch_size: int = 4,
    device_str: str = "cpu",
    save_dir: Path = Path("checkpoints"),
):
    """
    Exécute la validation croisée GroupKFold par pièce et ré-entraîne le modèle final.
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(device_str if torch.cuda.is_available() and device_str != "cpu" else "cpu")
    print(f"[Train] Device utilisé : {device}")

    transform = DataPipelineTransform(normalize_subcarriers=True)

    fold_accuracies = []
    fold_maes = []

    print("\n" + "=" * 55)
    print(f" Démarrage de la Cross-Validation GroupKFold ({n_splits} Folds)")
    print("=" * 55)

    for fold in range(n_splits):
        print(f"\n--- Fold {fold + 1} / {n_splits} ---")

        train_loader, val_loader = get_dataloaders(
            data_dir=data_dir,
            n_splits=n_splits,
            fold_index=fold,
            batch_size=batch_size,
            transform=transform,
            format_for_cnn=True,
        )

        model = RoomSenseCNN(in_channels=6, num_classes=5).to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

        best_val_acc = 0.0
        best_val_mae = float("inf")

        for epoch in range(1, epochs + 1):
            train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
            val_loss, val_acc, val_mae = evaluate(model, val_loader, criterion, device)
            scheduler.step()

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_val_mae = val_mae
                torch.save(model.state_dict(), save_dir / f"model_fold_{fold}.pt")

            if epoch % 5 == 0 or epoch == epochs:
                print(
                    f"Epoch {epoch:02d}/{epochs:02d} | "
                    f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc*100:.1f}% | "
                    f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc*100:.1f}% | Val MAE: {val_mae:.4f}"
                )

        print(f"--> Meilleur résultat Fold {fold + 1} : Val Acc = {best_val_acc*100:.1f}% | Val MAE = {best_val_mae:.4f}")
        fold_accuracies.append(best_val_acc)
        fold_maes.append(best_val_mae)

    print("\n" + "=" * 55)
    print(" RÉSULTATS GLOBAUX DE CROSS-VALIDATION")
    print("=" * 55)
    print(f"Accuracy moyenne : {np.mean(fold_accuracies)*100:.2f}% (+/- {np.std(fold_accuracies)*100:.2f}%)")
    print(f"MAE moyen        : {np.mean(fold_maes):.4f} (+/- {np.std(fold_maes):.4f})")
    print("=" * 55)

    # Entraînement du modèle final sur TOUTES les données (pour export ONNX)
    print("\n--- Entraînement du modèle final sur 100% des données ---")
    full_train_loader, _ = get_dataloaders(
        data_dir=data_dir,
        n_splits=n_splits,
        fold_index=None,  # Tous les échantillons
        batch_size=batch_size,
        transform=transform,
        format_for_cnn=True,
    )

    final_model = RoomSenseCNN(in_channels=6, num_classes=5).to(device)
    optimizer = optim.AdamW(final_model.parameters(), lr=lr, weight_decay=1e-4)

    for epoch in range(1, epochs + 1):
        loss, acc = train_one_epoch(final_model, full_train_loader, criterion, optimizer, device)

    final_path = save_dir / "best_model.pt"
    torch.save(final_model.state_dict(), final_path)
    print(f"[Succès] Modèle final sauvegardé dans : {final_path}")
    return final_model


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="RoomSense - Script d'entraînement CNN")
    parser.add_argument("--data_dir", type=str, default="data/labeled", help="Dossier contenant les données (.b2 et samples.csv)")
    parser.add_argument("--epochs", type=int, default=15, help="Nombre d'époques par fold")
    parser.add_argument("--batch_size", type=int, default=4, help="Taille des batchs")
    parser.add_argument("--lr", type=float, default=1e-3, help="Taux d'apprentissage")
    parser.add_argument("--n_splits", type=int, default=3, help="Nombre de folds GroupKFold")

    args = parser.parse_args()

    data_path = Path(args.data_dir)
    if not data_path.exists():
        print(f"[Info] Le chemin {data_path} n'existe pas encore localement. Prêt pour l'exécution avec les données.")
    else:
        run_cross_validation(
            data_dir=data_path,
            n_splits=args.n_splits,
            epochs=args.epochs,
            lr=args.lr,
            batch_size=args.batch_size,
        )
