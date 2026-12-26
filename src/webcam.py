import cv2

# open the default webcam
cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, img = cap.read()
    if not ret:
        break

    # 1. remove noise with a Gaussian filter
    blur = cv2.GaussianBlur(img, (5, 5), 0)

    # 2. convert from BGR (OpenCV default) to HSV
    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)

    # 3. equalize only the V channel (brightness)
    h, s, v = cv2.split(hsv)
    v = cv2.equalizeHist(v)
    hsv = cv2.merge([h, s, v])

    # convert back to BGR to display it
    result = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    cv2.imshow("original", img)
    cv2.imshow("preprocessed", result)

    k = cv2.waitKey(1)
    if k == 27: # exit with the key esc
        break

cap.release()
cv2.destroyAllWindows()