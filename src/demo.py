import time
import cv2

from preprocessing import preprocess
from skin_detection import detect_skin
from landmarks import create_landmarker, detect_hands, draw_hands
from classifier import load_classifier, predict_letter

# a letter is added to the subtitles when it is predicted
# for this many frames in a row with at least this confidence
STABLE_FRAMES = 15
MIN_CONFIDENCE = 0.8

landmarker = create_landmarker(num_hands=1)
model = load_classifier()

# open the default webcam
cap = cv2.VideoCapture(0)
start_time = time.time()
last_frame_time = time.time()

use_equalization = True
show_skin = False
mirror = True

subtitle = ""        # text shown at the bottom
last_letter = None   # letter predicted in the previous frame
same_count = 0       # how many frames in a row it has been the same
added = False        # if the current letter is already in the subtitle

while cap.isOpened():
    ret, img = cap.read()
    if not ret:
        break

    # mirror the image so it feels more natural
    img = cv2.flip(img, 1)

    # classical method: skin segmentation
    if show_skin:
        hsv = preprocess(img, use_equalization)
        mask = detect_skin(hsv)
        cv2.imshow("skin mask", mask)

    # learned method: hand landmarks
    timestamp_ms = int((time.time() - start_time) * 1000)
    hands = detect_hands(landmarker, img, timestamp_ms)
    draw_hands(img, hands)

    if len(hands) > 0:
        letter, confidence = predict_letter(model, hands[0], mirror)

        # show the prediction next to the wrist
        wrist_x, wrist_y = hands[0][0]
        text = f"{letter} {confidence:.0%}"
        cv2.putText(img, text, (wrist_x, wrist_y + 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 0), 3)

        # count how many frames in a row we get the same letter
        if letter == last_letter and confidence >= MIN_CONFIDENCE:
            same_count += 1
        else:
            same_count = 0
            added = False
        last_letter = letter

        # add it once when it is stable
        if same_count >= STABLE_FRAMES and not added:
            subtitle += letter
            added = True
    else:
        # no hand: reset, so the same letter can be added again
        last_letter = None
        same_count = 0
        added = False

    # subtitle bar at the bottom of the image
    height, width, _ = img.shape
    cv2.rectangle(img, (0, height - 60), (width, height), (0, 0, 0), -1)
    cv2.putText(img, subtitle[-30:], (20, height - 18),
                cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 3)

    # frames per second
    now = time.time()
    fps = 1 / (now - last_frame_time)
    last_frame_time = now
    cv2.putText(img, f"{fps:.0f} fps", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    cv2.imshow("demo", img)

    k = cv2.waitKey(1)
    if k == 27:  # exit with the key esc
        break
    if k == ord("s"):  # show or hide the skin mask
        show_skin = not show_skin
        if not show_skin:
            cv2.destroyWindow("skin mask")
    if k == ord("e"):  # turn equalization on and off
        use_equalization = not use_equalization
        print("Equalization:", use_equalization)
    if k == ord("m"):  # mirror the hand before classifying
        mirror = not mirror
        print("Mirror:", mirror)
    if k == 32:  # space key adds a space
        subtitle += " "
    if k == 8:  # backspace deletes the last character
        subtitle = subtitle[:-1]
    if k == ord("c"):  # clear the subtitle
        subtitle = ""

cap.release()
cv2.destroyAllWindows()
landmarker.close()