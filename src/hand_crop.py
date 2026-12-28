import cv2

def crop_hand(img, points, size=128, padding=0.25):
    """Cut a square image around the hand using its 21 points.
    padding adds some margin around the hand (0.25 = 25% on each side)."""
    xs = [x for x, y in points]
    ys = [y for x, y in points]

    # center and size of the square around the hand
    center_x = (min(xs) + max(xs)) / 2
    center_y = (min(ys) + max(ys)) / 2
    side = max(max(xs) - min(xs), max(ys) - min(ys)) * (1 + 2 * padding)
    half = int(side / 2)
    if half == 0:
        return None

    # add a black border so the square never goes outside the image
    bordered = cv2.copyMakeBorder(img, half, half, half, half,
                                  cv2.BORDER_CONSTANT, value=(0, 0, 0))
    cx = int(center_x) + half
    cy = int(center_y) + half
    crop = bordered[cy - half:cy + half, cx - half:cx + half]

    return cv2.resize(crop, (size, size))