import math


def normalize_hand(points):
    """Make the 21 points independent of the position and size of the hand.
    Returns a flat list of 42 numbers (x0, y0, x1, y1, ...)."""
    # move the points so the wrist (point 0) is at (0, 0)
    wrist_x, wrist_y = points[0]
    moved = [(x - wrist_x, y - wrist_y) for x, y in points]

    # divide by the distance from the wrist to the base of the middle finger (point 9)
    size = math.hypot(moved[9][0], moved[9][1])
    if size == 0:
        size = 1

    features = []
    for x, y in moved:
        features.append(x / size)
        features.append(y / size)
    return features