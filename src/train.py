# train.py
"""Room-grouped cross-validation and final training orchestration."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

try:
    from dataset import (
        get_cross_validation_loaders,
        get_full_training_loader,
    )
    from models import StatisticalMLP
except ImportError:
    from dataset import get_cross_validation_loaders, get_full_training_loader
    from models import StatisticalMLP


@torch.no_grad()
def evaluate(model: nn.Module, val_loader) -> tuple[float, float]:
    """Return exact accuracy and headcount MAE for a validation loader."""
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
        raise ValueError("Cannot evaluate an empty validation loader")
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

        message = (
            f"Epoch {epoch}/{epochs} - "
            f"loss: {total_loss / max(sample_count, 1):.4f}"
        )
        if val_loader is not None:
            accuracy, mae = evaluate(model, val_loader)
            last_metrics = (accuracy, mae)
            message += f" - validation accuracy: {accuracy:.3f} - validation MAE: {mae:.3f}"
        print(message)

    return last_metrics


def run_cross_validation(
    data_dir: str | Path,
    n_splits: int = 3,
    epochs: int = 20,
    learning_rate: float = 1e-2,
    seed: int = 0,
) -> list[tuple[float, float]]:
    """Train and evaluate a fresh model on every room-grouped fold."""
    fold_metrics = []
    for fold_index in range(n_splits):
        print(f"\n--- Cross-validation fold {fold_index + 1}/{n_splits} ---")
        train_loader, val_loader = get_cross_validation_loaders(
            data_dir,
            fold_index=fold_index,
            n_splits=n_splits,
            seed=seed,
        )
        torch.manual_seed(seed + fold_index)
        model = StatisticalMLP()
        metrics = _train_epochs(
            model,
            train_loader,
            epochs,
            learning_rate,
            val_loader,
        )
        if metrics is None:
            raise RuntimeError("Cross-validation fold did not produce validation metrics")
        fold_metrics.append(metrics)
        print(
            f"Fold {fold_index + 1}: accuracy={metrics[0]:.3f}, "
            f"MAE={metrics[1]:.3f}"
        )

    accuracies = [accuracy for accuracy, _ in fold_metrics]
    maes = [mae for _, mae in fold_metrics]
    print(
        "\nCross-validation summary: "
        f"accuracy={np.mean(accuracies):.3f} +/- {np.std(accuracies):.3f}, "
        f"MAE={np.mean(maes):.3f} +/- {np.std(maes):.3f}"
    )
    return fold_metrics


def train_model(
    data_dir: str | Path,
    epochs: int = 20,
    learning_rate: float = 1e-2,
    test_rooms: list | None = None,
    val_rooms: list | None = None,
    seed: int = 0,
    n_splits: int = 3,
) -> nn.Module:
    """Cross-validate by room, then train the returned model on all samples."""
    if test_rooms is not None or val_rooms is not None:
        raise ValueError(
            "Explicit room holdout arguments are not supported by the "
            "cross-validation training path; use n_splits instead."
        )

    run_cross_validation(
        data_dir,
        n_splits=n_splits,
        epochs=epochs,
        learning_rate=learning_rate,
        seed=seed,
    )

    print("\n--- Training final model on all complete labelled samples ---")
    train_loader = get_full_training_loader(data_dir, seed=seed)
    torch.manual_seed(seed)
    model = StatisticalMLP()
    _train_epochs(
        model,
        train_loader,
        epochs,
        learning_rate,
    )
    print("Training complete. Returning the trained model.")
    return model


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train RoomSense on labelled CSI/ATI samples."
    )
    parser.add_argument(
        "data_dir",
        nargs="?",
        type=Path,
        default=Path("data/labeled"),
        help="Directory containing samples.csv and CSI/ATI files (default: data/labeled)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("model.pt"),
        help="Path for the trained PyTorch state dict (default: model.pt)",
    )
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
    print(f"Saved trained model weights to {args.output}")


#if __name__ == "__main__":
#    main()