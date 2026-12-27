import os
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay

from landmarks import create_landmarker, detect_hands, PROJECT_DIR
from classifier import load_classifier, predict_letter
from image_io import read_image

TEST_DIR = os.path.join(PROJECT_DIR, "data", "webcam_test")
IMAGES_DIR = os.path.join(PROJECT_DIR, "report", "images")

landmarker = create_landmarker(num_hands=1, video_mode=False)
model = load_classifier()

y_true = []
y_pred = []
no_hand = 0

# go through every person and every letter
for person in sorted(os.listdir(TEST_DIR)):
    for letter in sorted(os.listdir(os.path.join(TEST_DIR, person))):
        folder = os.path.join(TEST_DIR, person, letter)
        for name in os.listdir(folder):
            img = read_image(os.path.join(folder, name))
            hands = detect_hands(landmarker, img)

            y_true.append(letter)
            if len(hands) == 0:
                y_pred.append("no hand")  # counts as an error
                no_hand += 1
            else:
                # the saved images are not mirrored, so mirror=False here
                predicted, confidence = predict_letter(model, hands[0], mirror=False)
                y_pred.append(predicted)

landmarker.close()

print("Images:", len(y_true))
print("No hand detected:", no_hand)
print(f"Webcam test accuracy: {accuracy_score(y_true, y_pred):.3f}")
print(classification_report(y_true, y_pred, zero_division=0))

# confusion matrix for the report
fig, ax = plt.subplots(figsize=(10, 10))
ConfusionMatrixDisplay.from_predictions(y_true, y_pred, ax=ax, colorbar=False)
ax.set_title("Keypoint classifier - confusion matrix (webcam test)")
plt.tight_layout()
plt.savefig(os.path.join(IMAGES_DIR, "webcam_confusion_matrix_keypoints.png"))
print("Confusion matrix saved")