import os
import cv2
import mediapipe as mp

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(PROJECT_DIR, "models", "hand_landmarker.task")

# pairs of points that are joined with a line to draw the hand
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # index finger
    (5, 9), (9, 10), (10, 11), (11, 12),     # middle finger
    (9, 13), (13, 14), (14, 15), (15, 16),   # ring finger
    (13, 17), (17, 18), (18, 19), (19, 20),  # little finger
    (0, 17),                                 # palm
]


def create_landmarker(num_hands=2, video_mode=True):
    """Load the pretrained MediaPipe hand landmark model.
    Use video_mode=True for the webcam and video_mode=False for single images."""
    # read the model file ourselves
    with open(MODEL_PATH, "rb") as f:
        model_data = f.read()

    if video_mode:
        mode = mp.tasks.vision.RunningMode.VIDEO
    else:
        mode = mp.tasks.vision.RunningMode.IMAGE

    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=model_data),
        running_mode=mode,
        num_hands=num_hands,
    )
    return mp.tasks.vision.HandLandmarker.create_from_options(options)


def detect_hands(landmarker, img, timestamp_ms=None):
    """Return a list of hands, each one a list of 21 (x, y) points in pixels.
    Pass timestamp_ms in video mode, leave it empty in image mode."""
    # MediaPipe needs RGB, OpenCV gives BGR
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    if timestamp_ms is None:
        result = landmarker.detect(mp_image)
    else:
        result = landmarker.detect_for_video(mp_image, timestamp_ms)

    # the model gives coordinates between 0 and 1, so we scale them to pixels
    height, width, _ = img.shape
    hands = []
    for hand in result.hand_landmarks:
        points = [(int(p.x * width), int(p.y * height)) for p in hand]
        hands.append(points)
    return hands


def draw_hands(img, hands):
    """Draw the skeleton and the 21 points of each hand on the image."""
    for points in hands:
        for a, b in HAND_CONNECTIONS:
            cv2.line(img, points[a], points[b], (0, 255, 0), 2)
        for x, y in points:
            cv2.circle(img, (x, y), 4, (0, 0, 255), -1)