import os
import csv
import random
import shutil
import tempfile
import cv2
import numpy as np

from landmarks import create_landmarker, detect_hands, PROJECT_DIR
from hand_tracking import HandTracker
from sequence_features import sequence_from_track, SEQUENCE_LENGTH

# We had to use two video datasets. ASL Citizen has the full words but no single letters,
# so the J and Z come from a separate Kaggle dataset.
ASL_CITIZEN_LIST = os.path.join(PROJECT_DIR, "data", "asl_citizen", "our_videos.csv")
ASL_CITIZEN_DIR = os.path.join(PROJECT_DIR, "data", "asl_citizen", "videos")
JZ_DIR = os.path.join(PROJECT_DIR, "data", "jz_videos", "UCF50")
OUTPUT_FILE = os.path.join(PROJECT_DIR, "data", "sign_sequences.npz")
LOG_FILE = os.path.join(PROJECT_DIR, "data", "sign_sequences_log.csv")

# nothing gets thrown out here, every video is saved with how well the hand was found
# and the training script decides which ones are good enough

# The J and Z dataset has about 350 .avi videos per letter plus a few extra .mp4 ones that
# were added later by someone else. We only take 20 .avi per letter (otherwise J and Z would
# have ten times more videos than the words) and keep the .mp4 ones for testing.
JZ_TRAIN = 16
JZ_VAL = 4
JZ_TEST = 13


def list_videos():
    """Every video we're going to use, as (path, sign, split, source, person)."""
    videos = []

    # our_videos.csv is the part of the ASL Citizen split files that has our 15 words.
    # We keep their official split, where the people in test never appear in train.
    with open(ASL_CITIZEN_LIST, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            path = os.path.join(ASL_CITIZEN_DIR, row["sign"], row["video_file"])
            videos.append((path, row["sign"], row["split"], "asl_citizen", row["participant"]))

    random.seed(42)  # so we always pick the same videos
    for letter in ["j", "z"]:
        folder = os.path.join(JZ_DIR, letter)
        files = sorted(os.listdir(folder))
        avi = random.sample([f for f in files if f.lower().endswith(".avi")], JZ_TRAIN + JZ_VAL)
        mp4 = [f for f in files if f.lower().endswith(".mp4")]
        mp4 = random.sample(mp4, min(JZ_TEST, len(mp4)))
        for i, name in enumerate(avi):
            split = "train" if i < JZ_TRAIN else "val"
            videos.append((os.path.join(folder, name), letter.upper(), split, "signnn", "unknown"))
        for name in mp4:
            videos.append((os.path.join(folder, name), letter.upper(), "test", "extra_mp4", "unknown"))

    return videos


def read_frames(path):
    # VideoCapture can't open paths with symbols like º on Windows (one of our laptops has one),
    # so in that case the video gets copied somewhere safe first
    temp_path = None
    if not path.isascii():
        temp_path = os.path.join(tempfile.gettempdir(), "sign_video" + os.path.splitext(path)[1])
        shutil.copy(path, temp_path)

    cap = cv2.VideoCapture(temp_path or path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    frames = []
    while True:
        ret, img = cap.read()
        if not ret:
            break
        frames.append(img)
    cap.release()

    if temp_path:
        os.remove(temp_path)
    return frames, fps


def process_video(path):
    """Tracks the hands through the video. Returns the sequence, the frames with a hand and the sign's length."""
    frames, fps = read_frames(path)
    if len(frames) == 0:
        return None, 0, 0

    # new landmarker per video, in video mode the timestamps can never go backwards
    landmarker = create_landmarker(num_hands=2, video_mode=True)
    tracker = HandTracker()
    for i, img in enumerate(frames):
        timestamp_ms = int(i * 1000 / fps)
        hands = detect_hands(landmarker, img, timestamp_ms)
        tracker.step(hands, i)
    landmarker.close()

    track = tracker.signing_track()
    if track is None:
        return None, 0, 0

    # the videos start and end with the hands down, so we only count from the first
    # to the last frame where the hand was found, that's where the sign actually is
    found = sorted(f for f, p in track.points.items() if p is not None)
    sign_length = found[-1] - found[0] + 1
    return sequence_from_track(track), len(found), sign_length


videos = list_videos()
print("Videos to process:", len(videos))

sequences, signs, splits, sources, people, names, found_frames, rates = [], [], [], [], [], [], [], []
log = []

for n, (path, sign, split, source, person) in enumerate(videos, start=1):
    sequence, found, sign_length = process_video(path)
    rate = found / sign_length if sign_length else 0.0
    log.append([os.path.basename(path), sign, split, source, found, sign_length, f"{rate:.2f}"])

    if sequence is None:
        print(f"{n}/{len(videos)} {sign} {split}: no hand found")
        continue
    print(f"{n}/{len(videos)} {sign} {split}: hand in {found} of {sign_length} frames ({rate:.0%})")

    sequences.append(sequence)
    signs.append(sign)
    splits.append(split)
    sources.append(source)
    people.append(person)
    names.append(os.path.basename(path))
    found_frames.append(found)
    rates.append(rate)

np.savez(OUTPUT_FILE,
         X=np.array(sequences, dtype=np.float32).reshape(-1, SEQUENCE_LENGTH, 44),
         sign=np.array(signs), split=np.array(splits), source=np.array(sources),
         person=np.array(people), video=np.array(names),
         found_frames=np.array(found_frames), detection_rate=np.array(rates))

# one line per video, also the ones where no hand was found at all
with open(LOG_FILE, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["video", "sign", "split", "source", "frames_with_hand", "sign_length", "detection_rate"])
    writer.writerows(log)

print(f"\nSaved {len(sequences)} of {len(videos)} videos (no hand at all in {len(videos) - len(sequences)})")
for split in ["train", "val", "test"]:
    print(f"  {split}: {splits.count(split)}")
print("Saved to", OUTPUT_FILE)