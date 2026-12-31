import os
import joblib
import numpy as np
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay

from landmarks import PROJECT_DIR
from sequence_features import mirror_sequence

DATA_FILE = os.path.join(PROJECT_DIR, "data", "sign_sequences.npz")
MODEL_FILE = os.path.join(PROJECT_DIR, "models", "sign_classifier.joblib")
IMAGES_DIR = os.path.join(PROJECT_DIR, "report", "images")

MIN_DETECTION = 0.7  # the hand has to be found in at least 70% of the frames of the sign

# GOOD done with one hand is basically the same sign as THANK YOU, signers tell them apart
# from context, which we don't have. with it, 8 of 12 GOOD videos ended up as THANK YOU
EXCLUDED = ["GOOD"]

data = np.load(DATA_FILE)
good = (data["detection_rate"] >= MIN_DETECTION) & ~np.isin(data["sign"], EXCLUDED)
print(f"Videos: {len(good)}, used: {good.sum()}, left out: {(~good).sum()}")

X = data["X"][good]
y = data["sign"][good]
split = data["split"][good]
source = data["source"][good]

train, val, test = split == "train", split == "val", split == "test"
print("Train:", train.sum(), "Validation:", val.sum(), "Test:", test.sum())

# every training video gets a mirrored copy too, like the same sign done by a left-handed person.
# only on train, validation and test stay as they are
X_train = np.concatenate([X[train], np.array([mirror_sequence(s) for s in X[train]])])
y_train = np.concatenate([y[train], y[train]])

def flat(sequences):
    # the network wants one row per video, so the 20 frames x 44 values go one after another
    return sequences.reshape(len(sequences), -1)

model = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=1000, random_state=42)
model.fit(flat(X_train), y_train)

print(f"Train accuracy: {accuracy_score(y_train, model.predict(flat(X_train))):.3f}")
print(f"Validation accuracy: {accuracy_score(y[val], model.predict(flat(X[val]))):.3f}")

y_pred = model.predict(flat(X[test]))
print(f"Test accuracy: {accuracy_score(y[test], y_pred):.3f}")

# words and letters come from different datasets, so it's worth seeing them apart
for name in np.unique(source[test]):
    part = source[test] == name
    print(f"  test {name}: {accuracy_score(y[test][part], y_pred[part]):.3f} ({part.sum()} videos)")

print(classification_report(y[test], y_pred, zero_division=0))

os.makedirs(IMAGES_DIR, exist_ok=True)
fig, ax = plt.subplots(figsize=(10, 10))
ConfusionMatrixDisplay.from_predictions(y[test], y_pred, ax=ax, colorbar=False, xticks_rotation=90)
ax.set_title("Moving signs - confusion matrix (test set)")
plt.tight_layout()
plt.savefig(os.path.join(IMAGES_DIR, "signs_confusion_matrix.png"))
print("Confusion matrix saved")

joblib.dump(model, MODEL_FILE)
print("Model saved to", MODEL_FILE)