# train.py

# Training and evaluation

"""Train returns the trained model."""
from pathlib import Path
import torch
from torch import nn
from models import StatisticalMLP
from dataset import get_dataloaders, get_dataloaders_by_room

@torch.no_grad()
def evaluate(model, val_loader):
    """
    Evaluate validation accuracy and mean absolute error (MAE).

    Args:
        model (nn.Module): The neural network model to evaluate.
        val_loader (DataLoader): DataLoader yielding validation batches.

    Returns:
        tuple: (accuracy, MAE) metrics over the validation dataset.
    """
    model.eval()
    correct = 0
    total_error = 0
    count = 0

    for frames, intervals, targets in val_loader:
        # Process samples within the current batch
        for i in range(frames.size(0)):
            logits = model(frames[i], intervals[i])
            prediction = logits.argmax().item()
            target = targets[i].item()

            correct += int(prediction == target)
            total_error += abs(prediction - target)
            count += 1

    return correct / count, total_error / count

def train_model(
    data_dir,
    epochs=20,
    learning_rate=1e-2,
    #val_ratio=0.2,
    test_rooms=None,
    val_rooms=None,
    seed=0,
):
    """
    Train the headcount model and return the trained PyTorch instance.

    Args:
        data_dir (str or Path): Path to the labeled dataset directory.
        epochs (int): Number of training epochs.
        learning_rate (float): Learning rate for the Adam optimizer.
        val_ratio (float): Ratio of data used for validation.
        seed (int): Seed for reproducibility.

    Returns:
        nn.Module: The trained model ready for export.
    """
    torch.manual_seed(seed)
    
    """
    train_loader, val_loader = get_dataloaders(data_dir, val_ratio=val_ratio, seed=seed)

    print(
        f"Training samples: {len(train_loader.dataset)} | "
        f"Validation samples: {len(val_loader.dataset) if val_loader else 0}"
    )"""
    
    # <--- MODIFICATION 3 : appel de get_dataloaders_by_room au lieu de get_dataloaders
    train_loader, val_loader, test_loader = get_dataloaders_by_room(
        data_dir,
        test_rooms=test_rooms,
        val_rooms=val_rooms,
        seed=seed
    )

    print(
        f"Training samples: {len(train_loader.dataset)} | "
        f"Validation samples: {len(val_loader.dataset) if val_loader else 0} | "
        f"Test samples: {len(test_loader.dataset) if test_loader else 0}"
    )

    model = StatisticalMLP()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0

        for frames, intervals, targets in train_loader:
            # Unpack individual sample from loader

            # 1. Prepare the input
            frame, interval, target = frames[0], intervals[0], targets[0]

            # 2. Reset gradients
            optimizer.zero_grad()

            # 3. Forward pass
            logits = model(frame, interval)

            # 4. Compute loss
            loss = criterion(logits.unsqueeze(0), target.unsqueeze(0))

            # 5. Backward pass
            loss.backward()

            # 6. Update model parameters
            optimizer.step()

            total_loss += loss.item()

        message = f"Epoch {epoch}/{epochs} - loss: {total_loss / len(train_loader):.4f}"
        if val_loader:
            accuracy, mae = evaluate(model, val_loader)
            message += (
                f" - validation accuracy: {accuracy:.3f}"
                f" - validation MAE: {mae:.3f}"
            )

        print(message)
    
    # <--- MODIFICATION 4 : évaluation sur le jeu de test indépendant
    if test_loader:
        test_acc, test_mae = evaluate(model, test_loader)
        print(f"\nFinal Test Evaluation -> Accuracy: {test_acc:.3f} | MAE: {test_mae:.3f}")

    print("Training complete. Returning the trained model.")
    return model
