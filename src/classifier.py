import os
import joblib

from landmarks import PROJECT_DIR
from features import normalize_hand

MODEL_FILE = os.path.join(PROJECT_DIR, "models", "alphabet_classifier.joblib")

def load_classifier():
    """Load the trained alphabet classifier."""
    return joblib.load(MODEL_FILE)


def predict_letter(model, points, mirror=False):
    """Return the predicted letter and its confidence (0 to 1) for one hand.
    mirror=True flips the hand horizontally before classifying."""
    features = normalize_hand(points)

    # the x values are in the even positions (x0, y0, x1, y1, ...)
    if mirror:
        for i in range(0, len(features), 2):
            features[i] = -features[i]

    probabilities = model.predict_proba([features])[0]
    best = probabilities.argmax()
    return model.classes_[best], probabilities[best]