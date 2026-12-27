import os
import csv
import random
import cv2
import numpy as np

from landmarks import create_landmarker, detect_hands, PROJECT_DIR
from features import normalize_hand

DATASET_DIR = os.path.join(PROJECT_DIR, "data", "ASL_Alphabet_Dataset", "asl_alphabet_train")
OUTPUT_FILE = os.path.join(PROJECT_DIR, "data", "alphabet_landmarks.csv")
IMAGES_PER_LETTER = 1000

# the 24 static letters (J and Z need movement)
LETTERS = [c for c in "ABCDEFGHIKLMNOPQRSTUVWXY"]


def read_image(path):
    """Read an image from any path. cv2.imread fails on Windows
    when the path has symbols like º, so we read the bytes with numpy."""
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)

random.seed(44)

landmarker = create_landmarker(num_hands=1, video_mode=False)

with open(OUTPUT_FILE, "w", newline="") as f:
    writer = csv.writer(f)

    for letter in LETTERS:
        folder = os.path.join(DATASET_DIR, letter)

        # pick random images from the whole folder, not the first ones,
        # because consecutive images are almost identical
        all_files = sorted(os.listdir(folder))
        files = random.sample(all_files, min(IMAGES_PER_LETTER, len(all_files)))
        found = 0
        not_read = 0

        for name in files:
            img = read_image(os.path.join(folder, name))
            if img is None:
                not_read += 1
                continue

            hands = detect_hands(landmarker, img)
            if len(hands) == 0:
                continue  # the model did not find a hand in this image

            writer.writerow([letter] + normalize_hand(hands[0]))
            found += 1

        print(f"{letter}: hand found in {found} of {len(files)} images ({not_read} could not be read)")

landmarker.close()
print("Saved to", OUTPUT_FILE)