# Loads MNIST images from folders and splits them for training/testing
import os
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

def load_mnist_from_folder(path="data/", img_size=(28, 28), flatten=True):
    
    """Loads MNIST dataset from the folder 1-9.
    Converts to grayscale and normalizes pixels to [0,1].
    Then it flattens each image to 784 values if flatten=True."""
    
    X, y = [], []
    for label in range(10):
        folder = os.path.join(path, str(label))
        for file in os.listdir(folder):
            if file.endswith(".png") or file.endswith(".jpg"):
                img = Image.open(os.path.join(folder, file)).convert("L")
                img = img.resize(img_size)
                arr = np.array(img, dtype=np.float32) / 255.0
                if flatten:
                    arr = arr.flatten()
                X.append(arr)
                y.append(label)

    X, y = np.array(X), np.array(y)

    # shuffle the data so labels aren’t grouped
    idx = np.arange(len(X))
    np.random.shuffle(idx)
    X, y = X[idx], y[idx]

    print("Unique labels found:", np.unique(y))
    return X, y


def get_train_test_split(X, y, train_ratio=0.8):
   
    #Splits data. 80% train, 20% test.
    
    return train_test_split(X, y, train_size=train_ratio, stratify=y, random_state=42)
