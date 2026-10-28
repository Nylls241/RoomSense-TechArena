
"""Train a RoomSense headcount classifier and return the trained model."""

import random
from pathlib import Path

import torch
from torch import nn

from dataset import RoomSenseDataset
from models import ExampleModel

@torch.no_grad()
def evaluate(model, dataset, indices):
    """Evaluate accuracy and mean absolute error."""
    model.eval()
    correct = 0
    total_error = 0

    for index in indices:
        frames, intervals, target = dataset[index]

        prediction = model(frames, intervals).argmax().item()
        target = target.item()

        correct += int(prediction == target)
        total_error += abs(prediction - target)

    count = len(indices)
    return correct / count, total_error / count


def train_model(
    data_dir,
    epochs=1,
    learning_rate=1e-2,
    val_ratio=0.2,
    seed=0,
):
    """Train the model and return it to the calling module."""
    random.seed(seed)
    torch.manual_seed(seed)

    data_dir = Path(data_dir)
    dataset = RoomSenseDataset(data_dir / "samples.csv", data_dir)
    print(f"Loaded {len(dataset)} samples.")

    # Split the samples into training and validation sets.
    indices = list(range(len(dataset)))
    random.shuffle(indices)

    if len(indices) > 1:
        val_count = max(1, int(len(indices) * val_ratio))
        val_indices = indices[:val_count]
        train_indices = indices[val_count:]
    else:
        train_indices = indices
        val_indices = []

    if not train_indices:
        raise ValueError("No training samples available.")

    print(
        f"Training samples: {len(train_indices)} | "
        f"Validation samples: {len(val_indices)}"
    )

    model = ExampleModel()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=learning_rate
    )

    for epoch in range(1, epochs + 1):
        model.train()
        random.shuffle(train_indices)
        total_loss = 0.0

        for index in train_indices:
            frames, intervals, target = dataset[index]

            optimizer.zero_grad()

            logits = model(frames, intervals)
            loss = criterion(logits.unsqueeze(0), target.unsqueeze(0))

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        message = (
            f"Epoch {epoch}/{epochs} - "
            f"loss: {total_loss / len(train_indices):.4f}"
        )

        if val_indices:
            accuracy, mae = evaluate(model, dataset, val_indices)
            message += (
                f" - validation accuracy: {accuracy:.3f}"
                f" - validation MAE: {mae:.3f}"
            )

        print(message)

    print("Training complete. Returning the trained model.")
    return model