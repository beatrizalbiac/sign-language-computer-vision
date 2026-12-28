import os
import csv
import random

from landmarks import create_landmarker, detect_hands, PROJECT_DIR
from hand_crop import crop_hand
from image_io import read_image, save_image

DATASET_DIR = os.path.join(PROJECT_DIR, "data", "ASL_Alphabet_Dataset", "asl_alphabet_train")
OUTPUT_DIR = os.path.join(PROJECT_DIR, "data", "alphabet_crops")
LABELS_FILE = os.path.join(OUTPUT_DIR, "labels.csv")
IMAGES_PER_LETTER = 1000

# the 24 static letters (J and Z need movement)
LETTERS = [c for c in "ABCDEFGHIKLMNOPQRSTUVWXY"]

# same seed and same order as extract_landmarks.py, so we use exactly
# the same images and the crops are in the same order as the landmarks csv
random.seed(44)

os.makedirs(OUTPUT_DIR, exist_ok=True)
landmarker = create_landmarker(num_hands=1, video_mode=False)
count = 0

with open(LABELS_FILE, "w", newline="") as f:
    writer = csv.writer(f)

    for letter in LETTERS:
        folder = os.path.join(DATASET_DIR, letter)
        all_files = sorted(os.listdir(folder))
        files = random.sample(all_files, min(IMAGES_PER_LETTER, len(all_files)))
        found = 0

        for name in files:
            img = read_image(os.path.join(folder, name))
            if img is None:
                continue

            hands = detect_hands(landmarker, img)
            if len(hands) == 0:
                continue  # same images skipped as in the landmarks csv

            crop = crop_hand(img, hands[0])
            if crop is None:
                continue

            file_name = f"{count:05d}.jpg"
            save_image(os.path.join(OUTPUT_DIR, file_name), crop)
            writer.writerow([file_name, letter])
            count += 1
            found += 1

        print(f"{letter}: {found} crops")

landmarker.close()
print("Total crops:", count)
print("Saved to", OUTPUT_DIR)