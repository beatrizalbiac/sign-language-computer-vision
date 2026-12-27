import cv2
import numpy as np

# skin color range in HSV
LOWER_SKIN = np.array([0, 48, 80])
UPPER_SKIN = np.array([20, 255, 255])

def detect_skin(hsv):
    """Return a binary mask with the skin pixels in white."""
    return cv2.inRange(hsv, LOWER_SKIN, UPPER_SKIN)


def skin_edges(mask):
    """Return the outline of the skin regions using Canny."""
    return cv2.Canny(mask, 100, 200)