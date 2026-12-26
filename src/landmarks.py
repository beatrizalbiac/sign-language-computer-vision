import time
import cv2
import mediapipe as mp

MODEL_PATH = "models/hand_landmarker.task"

# pairs of points that are joined with a line to draw the hand
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # index finger
    (5, 9), (9, 10), (10, 11), (11, 12),     # middle finger
    (9, 13), (13, 14), (14, 15), (15, 16),   # ring finger
    (13, 17), (17, 18), (18, 19), (19, 20),  # little finger
    (0, 17),                                 # palm
]

# set up the pretrained hand landmark model
options = mp.tasks.vision.HandLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=mp.tasks.vision.RunningMode.VIDEO,
    num_hands=2,
)
landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)

# CHANGE THIS FOR A FUNTCION LATER ON 
# open the default webcam
cap = cv2.VideoCapture(0)
start_time = time.time()

while cap.isOpened():
    ret, img = cap.read()
    if not ret:
        break

    # mirror the image so it feels more natural
    img = cv2.flip(img, 1)

    # MediaPipe needs RGB, OpenCV gives BGR
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    # in video mode the model needs the time of each frame in milliseconds
    timestamp_ms = int((time.time() - start_time) * 1000)
    result = landmarker.detect_for_video(mp_image, timestamp_ms)

    # draw the 21 points of each detected hand
    height, width, _ = img.shape
    for hand in result.hand_landmarks:
        # the model gives coordinates between 0 and 1, so we scale them to pixels
        points = [(int(p.x * width), int(p.y * height)) for p in hand]

        for a, b in HAND_CONNECTIONS:
            cv2.line(img, points[a], points[b], (0, 255, 0), 2)
        for x, y in points:
            cv2.circle(img, (x, y), 4, (0, 0, 255), -1)

    cv2.imshow("hand landmarks", img)

    k = cv2.waitKey(1)
    if k == 27:  # exit with the key esc
        break

cap.release()
cv2.destroyAllWindows()
landmarker.close()