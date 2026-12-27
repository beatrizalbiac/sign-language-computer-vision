import time
import cv2

from preprocessing import preprocess
from skin_detection import detect_skin
from landmarks import create_landmarker, detect_hands, draw_hands

landmarker = create_landmarker()

# open the default webcam
cap = cv2.VideoCapture(0)
start_time = time.time()
use_equalization = True
show_skin = False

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

cap.release()
cv2.destroyAllWindows()
landmarker.close()