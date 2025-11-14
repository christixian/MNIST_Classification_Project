# linear classifier using PyTorch
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score
from data_loader import load_mnist_from_folder, get_train_test_split

# load and split data (80% train, 20% test)
X, y = load_mnist_from_folder("data/")
X_train, X_test, y_train, y_test = get_train_test_split(X, y)

# turn arrays into PyTorch tensors
X_train = torch.tensor(X_train, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.long)
X_test = torch.tensor(X_test, dtype=torch.float32)
y_test = torch.tensor(y_test, dtype=torch.long)

# simple linear model: y = Wx + b
class LinearClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(784, 10)

    def forward(self, x):
        return self.fc(x)

model = LinearClassifier()
print(model)

# setup loss and optimizer
loss_fn = nn.CrossEntropyLoss()
opt = optim.SGD(model.parameters(), lr=0.01)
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

    losses.append(total_loss / len(X_train))
    print(f"Epoch [{e+1}/{epochs}] Loss: {total_loss:.4f}")

# test accuracy
model.eval()
with torch.no_grad():
    out = model(X_test)
    preds = torch.argmax(out, dim=1).numpy()
    acc = accuracy_score(y_test, preds) * 100
print(f"Test Accuracy: {acc:.2f}%")

# misclassified samples count 
wrong = [i for i in range(len(y_test)) if preds[i] != y_test[i]]
print(f"Misclassified samples: {len(wrong)}")
