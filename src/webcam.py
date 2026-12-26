import cv2
import numpy as np

# skin color range in HSV
LOWER_SKIN = np.array([0, 48, 80])
UPPER_SKIN = np.array([20, 255, 255])

# open the default webcam
cap = cv2.VideoCapture(0)
use_equalization = True

while cap.isOpened():
    ret, img = cap.read()
    if not ret:
        break

    # 1. remove noise with a Gaussian filter
    blur = cv2.GaussianBlur(img, (5, 5), 0)

    # 2. convert from BGR (OpenCV default) to HSV
    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)

    # 3. equalize only the V channel (brightness)
    if use_equalization:
        h, s, v = cv2.split(hsv)
        v = cv2.equalizeHist(v)
        hsv = cv2.merge([h, s, v])

    # 4. skin segmentation by thresholding in HSV
    mask = cv2.inRange(hsv, LOWER_SKIN, UPPER_SKIN)

    # 5. keep only the skin pixels of the original image
    skin = cv2.bitwise_and(img, img, mask=mask)

    # 6. hand outline with Canny edge detection
    edges = cv2.Canny(mask, 100, 200)

    cv2.imshow("original", img)
    cv2.imshow("mask", mask)
    cv2.imshow("skin", skin)
    cv2.imshow("edges", edges)

    k = cv2.waitKey(1)
    if k == 27:  # exit with the key esc
        break
    if k == ord("e"):  # turn equalization on and off
        use_equalization = not use_equalization
        print("Equalization:", use_equalization)

cap.release()
cv2.destroyAllWindows()