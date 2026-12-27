import os
import csv
import joblib
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay

from landmarks import PROJECT_DIR

DATA_FILE = os.path.join(PROJECT_DIR, "data", "alphabet_landmarks.csv")
MODEL_FILE = os.path.join(PROJECT_DIR, "models", "alphabet_classifier.joblib")
IMAGES_DIR = os.path.join(PROJECT_DIR, "report", "images")

# 1. load the landmarks: first column is the letter, the other 42 are the features
labels = []
features = []
with open(DATA_FILE, newline="") as f:
    for row in csv.reader(f):
        labels.append(row[0])
        features.append([float(x) for x in row[1:]])

X = np.array(features)
y = np.array(labels)
print("Samples:", len(y))

# 2. split into train (70%), validation (15%) and test (15%)
# stratify keeps the same proportion of each letter in every part
X_train, X_rest, y_train, y_rest = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(
    X_rest, y_rest, test_size=0.5, stratify=y_rest, random_state=42)
print("Train:", len(y_train), "Validation:", len(y_val), "Test:", len(y_test))

# 3. small fully connected neural network with two hidden layers
model = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=500, random_state=42)
model.fit(X_train, y_train)

# 4. accuracy on each part
train_acc = accuracy_score(y_train, model.predict(X_train))
val_acc = accuracy_score(y_val, model.predict(X_val))
print(f"Train accuracy: {train_acc:.3f}")
print(f"Validation accuracy: {val_acc:.3f}")

# 5. final evaluation on the test set (only used at the end)
y_pred = model.predict(X_test)
test_acc = accuracy_score(y_test, y_pred)
print(f"Test accuracy: {test_acc:.3f}")
print(classification_report(y_test, y_pred))

# 6. confusion matrix, saved as an image for the report
os.makedirs(IMAGES_DIR, exist_ok=True)
fig, ax = plt.subplots(figsize=(10, 10))
ConfusionMatrixDisplay.from_predictions(y_test, y_pred, ax=ax, colorbar=False)
ax.set_title("Alphabet classifier - confusion matrix (test set)")
plt.tight_layout()
plt.savefig(os.path.join(IMAGES_DIR, "alphabet_confusion_matrix.png"))
print("Confusion matrix saved")

# 7. save the trained model for the demo
joblib.dump(model, MODEL_FILE)
print("Model saved to", MODEL_FILE)