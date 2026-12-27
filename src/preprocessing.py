import cv2

def preprocess(img, use_equalization=True):
    """Remove noise, convert to HSV and equalize the brightness channel."""
    # remove noise with a Gaussian filter
    blur = cv2.GaussianBlur(img, (5, 5), 0)

    # convert from BGR to HSV
    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)

    # equalize only the V channel
    if use_equalization:
        h, s, v = cv2.split(hsv)
        v = cv2.equalizeHist(v)
        hsv = cv2.merge([h, s, v])

    return hsv