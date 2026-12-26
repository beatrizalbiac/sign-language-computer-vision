import cv2

cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, img = cap.read()
    if not ret:
        break

    cv2.imshow("preview", img)

    k = cv2.waitKey(1)
    if k == 27: # exit with the key esc
        break

cap.release()
cv2.destroyAllWindows()