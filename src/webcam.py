import cv2
import numpy as np

# skin color range in HSV
LOWER_SKIN_HSV = np.array([0, 48, 80])
UPPER_SKIN_HSV = np.array([20, 255, 255])

# skin color range in YCrCb
LOWER_SKIN_YCRCB = np.array([0, 133, 77])
UPPER_SKIN_YCRCB = np.array([255, 173, 127])

# open the default webcam
cap = cv2.VideoCapture(0)
use_equalization = True

while cap.isOpened():
    ret, img = cap.read()
    if not ret:
        break

    # 1. remove noise with a Gaussian filter
    blur = cv2.GaussianBlur(img, (5, 5), 0)

    # 2. convert from BGR (OpenCV default) to HSV and YCrCb
    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
    ycrcb = cv2.cvtColor(blur, cv2.COLOR_BGR2YCrCb)

    # 3. equalize only the brightness channel (V in HSV, Y in YCrCb)
    if use_equalization:
        h, s, v = cv2.split(hsv)
        v = cv2.equalizeHist(v)
        hsv = cv2.merge([h, s, v])

        y, cr, cb = cv2.split(ycrcb)
        y = cv2.equalizeHist(y)
        ycrcb = cv2.merge([y, cr, cb])

    # 4. skin segmentation by thresholding in each color space
    mask_hsv = cv2.inRange(hsv, LOWER_SKIN_HSV, UPPER_SKIN_HSV)
    mask_ycrcb = cv2.inRange(ycrcb, LOWER_SKIN_YCRCB, UPPER_SKIN_YCRCB)

    # 5. hand outline with Canny edge detection on each mask
    edges_hsv = cv2.Canny(mask_hsv, 100, 200)
    edges_ycrcb = cv2.Canny(mask_ycrcb, 100, 200)

    cv2.imshow("original", img)
    cv2.imshow("mask HSV", mask_hsv)
    cv2.imshow("mask YCrCb", mask_ycrcb)
    cv2.imshow("edges HSV", edges_hsv)
    cv2.imshow("edges YCrCb", edges_ycrcb)

    k = cv2.waitKey(1)
    if k == 27:  # exit with the key esc
        break
    if k == ord("e"):  # turn equalization on and off
        use_equalization = not use_equalization
        print("Equalization:", use_equalization)

cap.release()
cv2.destroyAllWindows()