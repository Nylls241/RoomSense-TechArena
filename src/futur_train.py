"""Train a RoomSense headcount classifier."""

import random
import torch
from torch import nn

from models import ExampleModel
from preprocessing import load_dataset


def train_model(data_dir, epochs=5, learning_rate=1e-2):
    """Train the model and return it."""

    # 1. Retrieve prepared data and labels.
    samples = load_dataset(data_dir)

    # 2. Split data into training and validation sets.
    train_samples, val_samples = split_samples(samples)

    # 3. Initialize model, loss function and optimizer.
    model = ExampleModel()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
    )

    # 4. Train the model.
    for epoch in range(epochs):
        model.train()
        random.shuffle(train_samples)

        total_loss = 0.0

        for frames, intervals, label in train_samples:
            optimizer.zero_grad()

            logits = model(frames, intervals)
            target = torch.tensor([label])

            loss = criterion(logits.unsqueeze(0), target)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(
            f"Epoch {epoch + 1}/{epochs} - "
            f"loss: {total_loss / len(train_samples):.4f}"
        )

        # 5. Evaluate the model.
        evaluate(model, val_samples)

    # 6. Return the trained model to export_onnx.py.
    return model