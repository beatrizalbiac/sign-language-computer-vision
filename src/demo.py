import time
import cv2
import numpy as np

from preprocessing import preprocess
from skin_detection import detect_skin
from landmarks import create_landmarker, detect_hands, draw_hands
from classifier import load_classifier, predict_letter
from hand_tracking import HandTracker
from motion import SignSegmenter, hand_speed
from sign_classifier import load_sign_classifier, predict_sign

# a letter goes into the subtitles when it's predicted this many frames in a row with this confidence
STABLE_FRAMES = 15
MIN_CONFIDENCE = 0.8
MIN_SIGN_CONFIDENCE = 0.5  # moving signs have fewer examples, so the bar is lower
COOLDOWN = 15              # after a moving sign, no letters for a bit (the hand is still finishing the sign)
KEEP_FRAMES = 200          # how much of the track history we keep, the demo can run for a long time

landmarker = create_landmarker(num_hands=1)
letter_model = load_classifier()
sign_model = load_sign_classifier()
tracker = HandTracker()
segmenter = SignSegmenter()

cap = cv2.VideoCapture(0)
start_time = time.time()
last_frame_time = time.time()
frame = 0

use_equalization = True
show_skin = False
mirror = True

subtitle = ""
last_letter = None
same_count = 0
added = False
last_track = None
last_sign_frame = -COOLDOWN
last_sign_text = ""
frame_times = []    # time between frames, for the fps summary at the end
process_times = []  # time spent on our own processing per frame (without waiting for the camera)

def add_word(text, word):
    # J and Z are letters, they stick to the letters around them, words get spaces
    if word in ("J", "Z"):
        return text + word
    if text and not text.endswith(" "):
        text += " "
    return text + word.replace("_", " ") + " "

def check_sign(segment):
    global subtitle, last_sign_frame, last_sign_text
    if segment is None:
        return
    sign, confidence = predict_sign(sign_model, segment)
    last_sign_text = f"{sign} {confidence:.0%}" if sign else ""
    if sign and confidence >= MIN_SIGN_CONFIDENCE:
        subtitle = add_word(subtitle, sign)
    last_sign_frame = frame

while cap.isOpened():
    ret, img = cap.read()
    if not ret:
        break
    process_start = time.time()
    img = cv2.flip(img, 1)  # mirror, feels more natural

    if show_skin:
        hsv = preprocess(img, use_equalization)
        cv2.imshow("skin mask", detect_skin(hsv))

    timestamp_ms = int((time.time() - start_time) * 1000)
    hands = detect_hands(landmarker, img, timestamp_ms)
    draw_hands(img, hands)
    tracker.step(hands, frame)
    tracker.finished.clear()  # lost hands don't matter in the live demo

    # the hand we follow is the one that was found in this frame
    current = [t for t in tracker.tracks if t.missed == 0]
    track = max(current, key=lambda t: len(t.states)) if current else None

    if track is None:
        # hand gone in the middle of a sign, so the sign ends here
        if segmenter.recording and last_track is not None:
            check_sign(segmenter.finish(last_track))
        last_letter, same_count, added = None, 0, False
    else:
        last_track = track
        check_sign(segmenter.update(track, frame))

        # old frames are never needed again
        for f in [f for f in track.states if f < frame - KEEP_FRAMES]:
            track.states.pop(f, None)
            track.points.pop(f, None)

        moving = segmenter.recording
        speed = hand_speed(track, frame)
        cv2.putText(img, f"{'MOVING' if moving else 'still'}  speed {speed:.3f}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255) if moving else (0, 255, 0), 2)

        # letters only when the hand is still and not right after a moving sign
        if not moving and frame - last_sign_frame > COOLDOWN:
            letter, confidence = predict_letter(letter_model, hands[0], mirror)
            wrist_x, wrist_y = hands[0][0]
            cv2.putText(img, f"{letter} {confidence:.0%}", (wrist_x, wrist_y + 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 0), 3)

            if letter == last_letter and confidence >= MIN_CONFIDENCE:
                same_count += 1
            else:
                same_count, added = 0, False
            last_letter = letter

            if same_count >= STABLE_FRAMES and not added:
                subtitle += letter
                added = True
        else:
            last_letter, same_count, added = None, 0, False

    # last moving sign recognized, handy to see what the model thought
    if last_sign_text:
        cv2.putText(img, f"last sign: {last_sign_text}", (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

    height, width, _ = img.shape
    cv2.rectangle(img, (0, height - 60), (width, height), (0, 0, 0), -1)
    cv2.putText(img, subtitle[-30:], (20, height - 18),
                cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 3)

    now = time.time()
    process_times.append(now - process_start)
    frame_times.append(now - last_frame_time)
    fps = 1 / max(now - last_frame_time, 1e-6)
    last_frame_time = now
    cv2.putText(img, f"{fps:.0f} fps", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    cv2.imshow("demo", img)
    frame += 1

    k = cv2.waitKey(1)
    if k == 27:  # esc
        break
    if k == ord("s"):
        show_skin = not show_skin
        if not show_skin:
            cv2.destroyWindow("skin mask")
    if k == ord("e"):
        use_equalization = not use_equalization
        print("Equalization:", use_equalization)
    if k == ord("m"):
        mirror = not mirror
        print("Mirror:", mirror)
    if k == 32:  # space
        subtitle += " "
    if k == 8:  # backspace
        subtitle = subtitle[:-1]
    if k == ord("c"):
        subtitle = ""

cap.release()
cv2.destroyAllWindows()
landmarker.close()

# skip the first second, the camera and the models are still warming up
times = np.array(frame_times[30:])
process = np.array(process_times[30:])
if len(times) > 0:
    print(f"\nFrames: {len(times)} ({times.sum():.0f} seconds)")
    print(f"Average fps: {1 / times.mean():.1f}")
    print(f"Slowest 5% of frames: {1 / np.percentile(times, 95):.1f} fps")
    print(f"Processing time per frame: {process.mean() * 1000:.0f} ms on average")