# CNN model
import torch
import torch.nn as nn
import torch.optim as optim
from data_loader import load_mnist_from_folder, get_train_test_split
import numpy as np

# load and split data (keep 2-D shape)
X, y = load_mnist_from_folder("data/", flatten=False)
print("Labels found:", np.unique(y))
print("Dataset shape:", X.shape, y.shape)
X_train, X_test, y_train, y_test = get_train_test_split(X, y)

# turn into torch tensors and add channel dimension
X_train = torch.tensor(X_train[:, None, :, :], dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.long)
X_test = torch.tensor(X_test[:, None, :, :], dtype=torch.float32)
y_test = torch.tensor(y_test, dtype=torch.long)

# Two conv layers + pooling + two fully connected layers
class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        x = self.conv(x)
        return self.fc(x)

model = CNN()
print(model)

# loss, optimizer, and settings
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
print(f"\nCNN Test Accuracy: {acc:.2f}%")

# misclassified samples count 
wrong = (preds != y_test).nonzero(as_tuple=True)[0]
print(f"Misclassified samples: {len(wrong)}")
