import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import shutil
import tempfile
import cv2

from landmarks import PROJECT_DIR

VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".webm", ".mkv")
BROKEN_DIR = os.path.join(PROJECT_DIR, "data", "broken_videos")
MIN_FRAMES = 5  # if there are less than 5 frames the video is considered broken


def count_frames(path):
    """Open a video and count the frames that can really be read.
    cv2.VideoCapture fails on Windows with paths that have symbols like º (like my case),
    so in that case we copy the video to a temporary file first."""
    temp_path = None
    if not path.isascii():
        temp_path = os.path.join(tempfile.gettempdir(), "check_video" + os.path.splitext(path)[1])
        shutil.copy(path, temp_path)

    cap = cv2.VideoCapture(temp_path or path)
    frames = 0
    if cap.isOpened():
        while True:
            ret, _ = cap.read()
            if not ret:
                break
            frames += 1
    cap.release()

    if temp_path:
        os.remove(temp_path)
    return frames


# folder to check: the one given when running the script, or the dataset ones
folder = sys.argv[1] if len(sys.argv) > 1 else os.path.join(PROJECT_DIR, "data", "asl_citizen", "videos")
print("Checking", folder)

total = 0
broken = []
for root, dirs, files in os.walk(folder):
    for name in files:
        if not name.lower().endswith(VIDEO_EXTENSIONS):
            continue
        total += 1
        path = os.path.join(root, name)
        frames = count_frames(path)
        if frames < MIN_FRAMES:
            broken.append((path, frames))

print(f"\nVideos checked: {total}")
print(f"Broken videos: {len(broken)}")

# move the broken ones to data/broken_videos, keeping their folders
for path, frames in broken:
    relative = os.path.relpath(path, folder)
    destination = os.path.join(BROKEN_DIR, relative)
    os.makedirs(os.path.dirname(destination), exist_ok=True)
    shutil.move(path, destination)
    print(f"  moved ({frames} frames): {relative}")