import os
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay

from landmarks import create_landmarker, detect_hands, PROJECT_DIR
from classifier import load_classifier, predict_letter
from cnn_classifier import load_cnn, predict_letter_cnn
from image_io import read_image

TEST_DIR = os.path.join(PROJECT_DIR, "data", "webcam_test")
IMAGES_DIR = os.path.join(PROJECT_DIR, "report", "images")
MODELS = ["keypoints", "cnn"]


def save_confusion_matrix(y_true, y_pred, title, file_name):
    """Draw the confusion matrix and save it as an image for the report."""
    fig, ax = plt.subplots(figsize=(10, 10))
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred, ax=ax, colorbar=False)
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(os.path.join(IMAGES_DIR, file_name))
    plt.close(fig)


def print_results(title, y_true, y_pred, no_hand=None):
    print(f"\n{title}")
    print("Images:", len(y_true))
    if no_hand is not None:
        print("No hand detected:", no_hand)
    print(f"Accuracy: {accuracy_score(y_true, y_pred):.3f}")


landmarker = create_landmarker(num_hands=1, video_mode=False)
keypoint_model = load_classifier()
cnn = load_cnn()

all_true = []
all_pred = {m: [] for m in MODELS}

# evaluate each person separately
for person in sorted(os.listdir(TEST_DIR)):
    y_true = []
    y_pred = {m: [] for m in MODELS}
    no_hand = 0

    for letter in sorted(os.listdir(os.path.join(TEST_DIR, person))):
        folder = os.path.join(TEST_DIR, person, letter)
        for name in os.listdir(folder):
            img = read_image(os.path.join(folder, name))
            hands = detect_hands(landmarker, img)

            y_true.append(letter)
            if len(hands) == 0:
                # no hand counts as an error for both models
                no_hand += 1
                for m in MODELS:
                    y_pred[m].append("no hand")
                continue

            # the saved images are not mirrored, so mirror=False here
            predicted, _ = predict_letter(keypoint_model, hands[0], mirror=False)
            y_pred["keypoints"].append(predicted)

            predicted, _ = predict_letter_cnn(cnn, img, hands[0])
            y_pred["cnn"].append(predicted if predicted else "no hand")

    # skip people whose folders are still empty
    if len(y_true) == 0:
        print(f"\nNo images for {person}, skipped")
        continue

    for m in MODELS:
        print_results(f"Results for {person} - {m}", y_true, y_pred[m], no_hand)
        print(classification_report(y_true, y_pred[m], zero_division=0))
        save_confusion_matrix(
            y_true, y_pred[m],
            f"{m} - webcam test ({person})",
            f"webcam_confusion_matrix_{m}_{person}.png")
        all_pred[m] += y_pred[m]

    all_true += y_true

landmarker.close()

# all people together
for m in MODELS:
    print_results(f"Results for all people - {m}", all_true, all_pred[m])
    save_confusion_matrix(
        all_true, all_pred[m],
        f"{m} - webcam test (all)",
        f"webcam_confusion_matrix_{m}_all.png")

print("\nConfusion matrices saved")