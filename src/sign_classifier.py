import os
import joblib

from landmarks import PROJECT_DIR
from sequence_features import sequence_from_track

MODEL_FILE = os.path.join(PROJECT_DIR, "models", "sign_classifier.joblib")

def load_sign_classifier():
    return joblib.load(MODEL_FILE)

def predict_sign(model, segment):
    """Predicted sign and its confidence for a Segment, or (None, 0) if it can't be built."""
    sequence = sequence_from_track(segment)
    if sequence is None:
        return None, 0.0
    probabilities = model.predict_proba([sequence.reshape(-1)])[0]
    best = probabilities.argmax()
    return model.classes_[best], probabilities[best]