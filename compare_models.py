# Compare performance of all models
import matplotlib.pyplot as plt
import numpy as np

# Final recorded accuracies from my runs
# Will vary slightly on differtnt runs
accuracies = {
    "KNN (k=3)": 97.20,
    "Naive Bayes": 83.92,
    "Linear Classifier": 88.73,
    "MLP": 97.52,
    "CNN": 98.90
}

# Print summary
print("\nModel Performance Summary:")
print("----------------------------------------")
for model, acc in accuracies.items():
    print(f"{model:20s}: {acc:.2f}%")
print("----------------------------------------")
print(f"Best Model: {max(accuracies, key=accuracies.get)} ({max(accuracies.values()):.2f}%)")

# Plot accuracy comparison
models = list(accuracies.keys())
values = list(accuracies.values())

plt.figure(figsize=(8, 5))
bars = plt.bar(models, values, color=["#5DADE2", "#F5B041", "#58D68D", "#AF7AC5", "#EC7063"])
plt.title("MNIST Model Accuracy Comparison")
plt.ylabel("Accuracy (%)")
plt.ylim(70, 100)

for bar in bars:
    plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() - 2,
             f"{bar.get_height():.2f}%", ha='center', va='bottom', color='white', fontweight='bold')

plt.xticks(rotation=30, ha='right')
plt.tight_layout()
plt.show()
