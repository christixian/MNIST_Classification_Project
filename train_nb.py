# Naive Bayes classifier using NumPy only
import numpy as np
from data_loader import load_mnist_from_folder, get_train_test_split

# load dataset and split 80/20
X, y = load_mnist_from_folder("data/")
X_train, X_test, y_train, y_test = get_train_test_split(X, y, train_ratio=0.8)
print("Train set:", X_train.shape, " Test set:", X_test.shape)

# binarize pixels (on/off)
X_train = (X_train > 0.5).astype(int)
X_test = (X_test > 0.5).astype(int)

# train Naive Bayes
num_classes = 10
num_features = X_train.shape[1]
priors = np.zeros(num_classes)
cond_probs = np.zeros((num_classes, num_features))

for c in range(num_classes):
    X_c = X_train[y_train == c]
    priors[c] = len(X_c) / len(X_train)
    # Laplace smoothing
    cond_probs[c] = (np.sum(X_c, axis=0) + 1) / (len(X_c) + 2)

# prediction
def predict_nb(x):
    probs = []
    for c in range(num_classes):
        log_prior = np.log(priors[c])
        log_like = np.sum(
            x * np.log(cond_probs[c]) + (1 - x) * np.log(1 - cond_probs[c])
        )
        probs.append(log_prior + log_like)
    return np.argmax(probs)

# test accuracy
y_pred = [predict_nb(x) for x in X_test]
acc = np.mean(np.array(y_pred) == y_test) * 100
print(f"Naive Bayes Accuracy: {acc:.2f}%")

# count misclassified samples 
mis_idx = [i for i in range(len(y_test)) if y_pred[i] != y_test[i]]
print(f"Misclassified samples: {len(mis_idx)}")
