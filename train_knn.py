import numpy as np
from data_loader import load_mnist_from_folder, get_train_test_split

# Load dataset
X, y = load_mnist_from_folder("data/")
print("Full dataset shape:", X.shape, y.shape)

# Random 80/20 split
X_train, X_test, y_train, y_test = get_train_test_split(X, y, train_ratio=0.8)
print("Train set:", X_train.shape, y_train.shape)
print("Test set:", X_test.shape, y_test.shape)

# Manual KNN
def predict_knn(x, X_train, y_train, k=3):
    distances = np.linalg.norm(X_train - x, axis=1)
    k_indices = np.argsort(distances)[:k]
    k_labels = y_train[k_indices]
    values, counts = np.unique(k_labels, return_counts=True)
    return values[np.argmax(counts)]

# Evaluate for k = 1, 3, 5
n_samples = 50   # of test samples (small for speed)
n_train = 2000   # of training samples (subset for speed)

for k in [1, 3, 5]:
    correct = 0
    for i in range(n_samples):
        pred = predict_knn(X_test[i], X_train[:n_train], y_train[:n_train], k=k)
        if pred == y_test[i]:
            correct += 1
    accuracy = correct / n_samples * 100
    print(f"Manual KNN Accuracy (k={k}) on {n_samples} samples: {accuracy:.2f}%")
