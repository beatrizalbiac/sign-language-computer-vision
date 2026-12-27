import cv2
import numpy as np

def read_image(path):
    """Read an image from any path. cv2.imread fails on Windows
    when the path has symbols like º, so we read the bytes with numpy."""
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def save_image(path, img):
    """Save an image to any path (cv2.imwrite has the same problem)."""
    ok, data = cv2.imencode(".jpg", img)
    if ok:
        data.tofile(path)