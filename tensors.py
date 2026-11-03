import torch
from torch import nn

# Training data
X = torch.tensor([
    [0.0, 0.0],
    [0.0, 1.0],
    [1.0, 0.0],
    [1.0, 1.0],
])

# Expected classes
y = torch.tensor([0, 0, 0, 1])

# Define the model
model = nn.Linear(2, 2)

# Define the loss function and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

# Train the model
for epoch in range(1000):
    # 1. Predict
    logits = model(X)

    # 2. Measure the error
    loss = criterion(logits, y)

    # 3. Calculate gradients
    optimizer.zero_grad()
    loss.backward()

    # 4. Update parameters
    optimizer.step()

    if (epoch + 1) % 200 == 0: # I don't understand here
        print(f"Epoch {epoch + 1}, Loss: {loss.item():.4f}")

# Test the trained model
with torch.no_grad():
    logits = model(X)
    predictions = logits.argmax(dim=1)

print("\nExpected classes:", y.tolist())
print("Predicted classes:", predictions.tolist())
