
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# Load data
train = pd.read_csv(
    "dataset/emnist-balanced-train.csv",
    header=None
)

test = pd.read_csv(
    "dataset/emnist-balanced-test.csv",
    header=None
)

# Separate features and labels
X_train = train.iloc[:, 1:].values
y_train = train.iloc[:, 0].values

X_test = test.iloc[:, 1:].values
y_test = test.iloc[:, 0].values

# Correct EMNIST orientation
X_train = X_train.reshape(-1, 28, 28)
X_train = X_train.transpose(0, 2, 1)
X_train = X_train.reshape(-1, 784)

X_test = X_test.reshape(-1, 28, 28)
X_test = X_test.transpose(0, 2, 1)
X_test = X_test.reshape(-1, 784)

# Load character mapping
mapping = {}

with open(
    "dataset/emnist-balanced-mapping.txt"
) as file:
    for line in file:
        label, code = map(int, line.split())
        mapping[label] = chr(code)

# Train model
print("Training started...")

model = RandomForestClassifier(
    n_estimators=50,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

print("Training completed!")

# Test model
predictions = model.predict(X_test)

accuracy = accuracy_score(
    y_test, predictions
)

print("Accuracy:", accuracy)

print(
    classification_report(
        y_test,
        predictions,
        zero_division=0
    )
)

# Create folders
os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

# Save model and mapping
joblib.dump(
    {
        "model": model,
        "mapping": mapping
    },
    "models/character_model.pkl"
)

# Accuracy graph
plt.figure(figsize=(6, 4))
plt.bar(
    ["Random Forest"],
    [accuracy * 100]
)
plt.ylabel("Accuracy (%)")
plt.title("Model Accuracy")
plt.ylim(0, 100)
plt.savefig("outputs/accuracy.png")
plt.close()

# Confusion matrix
cm = confusion_matrix(
    y_test,
    predictions
)

fig, ax = plt.subplots(figsize=(14, 12))

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=[
        mapping[i] for i in range(47)
    ]
)

display.plot(
    ax=ax,
    cmap="Blues",
    xticks_rotation=90,
    colorbar=False
)

plt.title("EMNIST Confusion Matrix")
plt.tight_layout()
plt.savefig("outputs/confusion_matrix.png")
plt.close()

print("All files saved successfully!")