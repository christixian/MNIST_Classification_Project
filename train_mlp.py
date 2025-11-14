# Multilayer Perceptron (MLP) using PyTorch
import torch
import torch.nn as nn
import torch.optim as optim
from data_loader import load_mnist_from_folder, get_train_test_split
import numpy as np

# load data and split 80/20
X, y = load_mnist_from_folder("data/")
print("Labels found:", np.unique(y))
X_train, X_test, y_train, y_test = get_train_test_split(X, y)

# convert to torch tensors
X_train = torch.tensor(X_train, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.long)
X_test = torch.tensor(X_test, dtype=torch.float32)
y_test = torch.tensor(y_test, dtype=torch.long)

# simple MLP model: 784 -> 256 -> 128 -> 10
class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(784, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        return self.layers(x)

model = MLP()
print(model)

# training setup
loss_fn = nn.CrossEntropyLoss()
opt = optim.Adam(model.parameters(), lr=0.001)
epochs = 10
batch_size = 128
losses = []

# training loop
for e in range(epochs):
    model.train()
    total_loss = 0
    for i in range(0, len(X_train), batch_size):
        xb = X_train[i:i+batch_size]
        yb = y_train[i:i+batch_size]

        opt.zero_grad()
        out = model(xb)
        loss = loss_fn(out, yb)
        loss.backward()
        opt.step()
        total_loss += loss.item()
    avg_loss = total_loss / (len(X_train) // batch_size)
    losses.append(avg_loss)
    print(f"Epoch [{e+1}/{epochs}] Loss: {avg_loss:.4f}")

# test accuracy
model.eval()
with torch.no_grad():
    out = model(X_test)
    preds = torch.argmax(out, dim=1)
    acc = (preds == y_test).float().mean().item() * 100
print(f"\nMLP Test Accuracy: {acc:.2f}%")

# misclassified samples count 
wrong = (preds != y_test).nonzero(as_tuple=True)[0]
print(f"Misclassified samples: {len(wrong)}")
