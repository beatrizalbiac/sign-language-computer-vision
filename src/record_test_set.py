import os
import cv2

from landmarks import PROJECT_DIR
from image_io import save_image

PERSON = "jorge"
OUTPUT_DIR = os.path.join(PROJECT_DIR, "data", "webcam_test", PERSON)
LETTERS = "ABCDEFGHIKLMNOPQRSTUVWXY"

# create one folder per letter
for letter in LETTERS:
    os.makedirs(os.path.join(OUTPUT_DIR, letter), exist_ok=True)

cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, img = cap.read()
    if not ret:
        break

    # show it mirrored so it is easy to sign, but save the original
    # (the dataset images are not mirrored)
    view = cv2.flip(img, 1)
    cv2.putText(view, "Press a letter key to save, Esc to exit", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.imshow("record test set", view)

    k = cv2.waitKey(1)
    if k == 27:  # exit with the key esc
        break

    # if the key is one of the letters, save the frame in that folder
    if 0 <= k < 256 and chr(k).upper() in LETTERS:
        letter = chr(k).upper()
        folder = os.path.join(OUTPUT_DIR, letter)

        # find the first number that is not used yet,
        # so deleted images are replaced and nothing is overwritten
        number = 0
        while os.path.exists(os.path.join(folder, f"{number}.jpg")):
            number += 1

        save_image(os.path.join(folder, f"{number}.jpg"), img)
        total = len(os.listdir(folder))
        print(f"Saved {letter} as {number}.jpg ({total} images)")

cap.release()
cv2.destroyAllWindows()