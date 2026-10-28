
"""Train a RoomSense headcount classifier and return the trained model."""

import csv
import random
from pathlib import Path

import blosc2
import numpy as np
import torch
from torch import nn

from models import ExampleModel

def load_sample(folder, identifier):
    """Load CSI and ATI data for one sample."""
    csi = blosc2.load_array(str(folder / f"CSI_{identifier}.b2"))
    ati = blosc2.load_array(str(folder / f"ATI_{identifier}.b2"))
    return csi, ati

def prepare(csi, ati):
    """Convert a sample into the model's input tensors."""
    frames = csi[:600].view(np.float32).reshape(600, 1, 3, 1024, 2).copy()
    intervals = ati[:600].copy()
    intervals[-1] = 0

    return torch.from_numpy(frames), torch.from_numpy(intervals)

def load_dataset(data_dir):
    """Load sample metadata and keep samples with both data files."""
    with (data_dir / "samples.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))

    rows = [
        row for row in rows
        if (data_dir / f"CSI_{row['identifier']}.b2").exists()
        and (data_dir / f"ATI_{row['identifier']}.b2").exists()
    ]

    if not rows:
        raise FileNotFoundError(
            f"No complete samples found in {data_dir}"
        )

    print(f"Loaded {len(rows)} samples.")
    return rows

@torch.no_grad()
def evaluate(model, data_dir, rows):
    """Evaluate accuracy and mean absolute error."""
    model.eval()
    correct = 0
    total_error = 0

    for row in rows:
        frames, intervals = prepare(
            *load_sample(data_dir, row["identifier"])
        )

        prediction = model(frames, intervals).argmax().item()
        target = int(row["headcount"])

        correct += int(prediction == target)
        total_error += abs(prediction - target)

    count = len(rows)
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
    rows = load_dataset(data_dir)

    # Split the samples into training and validation sets.
    random.shuffle(rows)

    if len(rows) > 1:
        val_count = max(1, int(len(rows) * val_ratio))
        val_rows = rows[:val_count]
        train_rows = rows[val_count:]
    else:
        train_rows = rows
        val_rows = []

    if not train_rows:
        raise ValueError("No training samples available.")

    print(
        f"Training samples: {len(train_rows)} | "
        f"Validation samples: {len(val_rows)}"
    )

    model = ExampleModel()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=learning_rate
    )

    for epoch in range(1, epochs + 1):
        model.train()
        random.shuffle(train_rows)
        total_loss = 0.0

        for row in train_rows:
            frames, intervals = prepare(
                *load_sample(data_dir, row["identifier"])
            )
            target = torch.tensor([int(row["headcount"])])

            optimizer.zero_grad()

            logits = model(frames, intervals)
            loss = criterion(logits.unsqueeze(0), target)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        message = (
            f"Epoch {epoch}/{epochs} - "
            f"loss: {total_loss / len(train_rows):.4f}"
        )

        if val_rows:
            accuracy, mae = evaluate(model, data_dir, val_rows)
            message += (
                f" - validation accuracy: {accuracy:.3f}"
                f" - validation MAE: {mae:.3f}"
            )

        print(message)

    print("Training complete. Returning the trained model.")
    return model