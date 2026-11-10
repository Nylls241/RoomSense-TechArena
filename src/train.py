# train.py
"""Room-grouped cross-validation and final training orchestration for semi-supervised RoomSense."""

import argparse
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn

try:
    from .dataset import (
        filter_rows_with_data,
        read_sample_rows,
        _make_loader,
        class_distribution,
    )
    from .models import StatisticalMLP
    from .splits import get_group_stratified_splits
except ImportError:
    from dataset import (
        filter_rows_with_data,
        read_sample_rows,
        _make_loader,
        class_distribution,
    )
    from models import StatisticalMLP
    from splits import get_group_stratified_splits


def load_combined_metadata(data_dir: Path, include_pseudo: bool = True) -> list[dict[str, str]]:
    """Lit les métadonnées étiquetées et fusionne optionnellement les pseudo-labels."""
    data_dir = Path(data_dir)
    rows = read_sample_rows(data_dir)
    valid_rows, _ = filter_rows_with_data(data_dir, rows)

    pseudo_csv = data_dir.parent / "unlabeled" / "pseudo_samples.csv"
    if include_pseudo and pseudo_csv.exists():
        import csv
        with pseudo_csv.open(newline="", encoding="utf-8") as file:
            pseudo_rows = list(csv.DictReader(file))
        
        unlabeled_dir = data_dir.parent / "unlabeled"
        valid_pseudo, _ = filter_rows_with_data(unlabeled_dir, pseudo_rows)
        
        for row in valid_pseudo:
            row["data_dir_override"] = str(unlabeled_dir)
            
        print(f"[Semi-Supervisé] Concaténation de {len(valid_pseudo)} pseudo-échantillons depuis {pseudo_csv}", flush=True)
        valid_rows.extend(valid_pseudo)
    
    return valid_rows


@torch.no_grad()
def evaluate(model: nn.Module, val_loader) -> tuple[float, float]:
    """Calcule la précision exacte et le MAE sur le loader de validation."""
    model.eval()
    correct = 0
    total_error = 0
    count = 0

    for frames, intervals, targets in val_loader:
        for index in range(frames.size(0)):
            logits = model(frames[index], intervals[index])
            prediction = int(logits.argmax().item())
            target = int(targets[index].item())
            correct += int(prediction == target)
            total_error += abs(prediction - target)
            count += 1

    if count == 0:
        raise ValueError("Le validation loader ne peut pas être vide")
    return correct / count, total_error / count


def _train_epochs(
    model: nn.Module,
    train_loader,
    epochs: int,
    learning_rate: float,
    val_loader=None,
) -> tuple[float, float] | None:
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    last_metrics = None
    total_samples = len(train_loader.dataset)

    print(f"  -> Démarrage de l'entraînement sur {total_samples} échantillons...", flush=True)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        sample_count = 0

        for frames, intervals, targets in train_loader:
            for index in range(frames.size(0)):
                optimizer.zero_grad()
                logits = model(frames[index], intervals[index])
                loss = criterion(
                    logits.unsqueeze(0),
                    targets[index].unsqueeze(0),
                )
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
                sample_count += 1

                if sample_count % 100 == 0 or sample_count == total_samples:
                    sys.stdout.write(
                        f"\r  Époque {epoch:02d}/{epochs:02d} | Progression: {sample_count}/{total_samples} "
                        f"({sample_count/total_samples*100:.1f}%) | Loss: {total_loss/sample_count:.4f}"
                    )
                    sys.stdout.flush()

        sys.stdout.write("\n")
        sys.stdout.flush()

        if val_loader is not None:
            accuracy, mae = evaluate(model, val_loader)
            last_metrics = (accuracy, mae)
            print(f"  --> Résultat Époque {epoch:02d}: Val Acc = {accuracy:.3f} | Val MAE = {mae:.3f}", flush=True)

    return last_metrics


def run_cross_validation(
    data_dir: str | Path,
    n_splits: int = 3,
    epochs: int = 20,
    learning_rate: float = 1e-2,
    seed: int = 0,
) -> list[tuple[float, float]]:
    data_dir = Path(data_dir)
    rows = load_combined_metadata(data_dir, include_pseudo=True)
    splits = get_group_stratified_splits(rows, n_splits=n_splits, seed=seed)
    
    fold_metrics = []
    for fold_index in range(n_splits):
        print(f"\n=================== Fold {fold_index + 1}/{n_splits} ===================", flush=True)
        train_indices, val_indices = splits[fold_index]
        train_rows = [rows[i] for i in train_indices]
        val_rows = [rows[i] for i in val_indices]

        train_loader = _make_loader(data_dir, train_rows, batch_size=1, num_workers=0, transform=None, shuffle=True, seed=seed + fold_index)
        val_loader = _make_loader(data_dir, val_rows, batch_size=1, num_workers=0, transform=None, shuffle=False, seed=seed)

        torch.manual_seed(seed + fold_index)
        model = StatisticalMLP()
        metrics = _train_epochs(model, train_loader, epochs, learning_rate, val_loader)
        
        if metrics is None:
            raise RuntimeError("La validation croisée n'a pas retourné de métriques.")
        fold_metrics.append(metrics)
        print(f"Fold {fold_index + 1} Terminé -> Précision={metrics[0]:.3f}, MAE={metrics[1]:.3f}\n", flush=True)

    accuracies = [acc for acc, _ in fold_metrics]
    maes = [mae for _, mae in fold_metrics]
    print(
        "\n--- Résumé Validation Croisée --- "
        f"Précision={np.mean(accuracies):.3f} +/- {np.std(accuracies):.3f} | "
        f"MAE={np.mean(maes):.3f} +/- {np.std(maes):.3f}\n",
        flush=True
    )
    return fold_metrics


def train_model(
    data_dir: str | Path,
    epochs: int = 20,
    learning_rate: float = 1e-2,
    seed: int = 0,
    n_splits: int = 3,
) -> nn.Module:
    data_dir = Path(data_dir)
    
    run_cross_validation(
        data_dir,
        n_splits=n_splits,
        epochs=epochs,
        learning_rate=learning_rate,
        seed=seed,
    )

    print("\n--- Entraînement du modèle final sur toutes les données ---", flush=True)
    all_rows = load_combined_metadata(data_dir, include_pseudo=True)
    train_loader = _make_loader(data_dir, all_rows, batch_size=1, num_workers=0, transform=None, shuffle=True, seed=seed)
    
    torch.manual_seed(seed)
    model = StatisticalMLP()
    _train_epochs(model, train_loader, epochs, learning_rate)
    print("\nEntraînement final terminé avec succès.", flush=True)
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Entraînement RoomSense Semi-Supervisé.")
    parser.add_argument("data_dir", nargs="?", type=Path, default=Path("data/labeled"))
    parser.add_argument("--output", type=Path, default=Path("model.pt"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=1e-2)
    parser.add_argument("--n-splits", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    model = train_model(
        args.data_dir,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        n_splits=args.n_splits,
        seed=args.seed,
    )
    torch.save(model.state_dict(), args.output)
    print(f"Poids du modèle sauvegardés dans {args.output}", flush=True)


if __name__ == "__main__":
    main()