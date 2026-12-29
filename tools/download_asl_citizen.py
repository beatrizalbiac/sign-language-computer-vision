import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import csv
import time
import shutil
import tempfile
import zipfile

from kaggle.api.kaggle_api_extended import KaggleApi

from landmarks import PROJECT_DIR

DATASET = "abd0kamel/asl-citizen"
LIST_FILE = os.path.join(PROJECT_DIR, "data", "asl_citizen", "our_videos.csv")
VIDEOS_DIR = os.path.join(PROJECT_DIR, "data", "asl_citizen", "videos")
TRIES = 3

api = KaggleApi()
api.authenticate()  # uses the token in .kaggle/kaggle.json (that i manually downloaded from kaggle)


def find_files(folder):
    found = []
    for root, dirs, files in os.walk(folder):
        for name in files:
            found.append(os.path.join(root, name))
    return found


def download(video_file, final_path):
    """Download one video into an empty temporary folder and move it to final_path.
    Kaggle keeps the folders of the dataset (ASL_Citizen/videos/...) and may change
    the file name, so we look for the file in every subfolder."""
    temp_dir = tempfile.mkdtemp()
    try:
        api.dataset_download_file(DATASET, "ASL_Citizen/videos/" + video_file,
                                  path=temp_dir, quiet=True)

        # unzips if needed
        for path in find_files(temp_dir):
            if path.endswith(".zip"):
                with zipfile.ZipFile(path) as z:
                    z.extractall(temp_dir)
                os.remove(path)

        files = find_files(temp_dir)
        if len(files) == 0:
            raise FileNotFoundError("nothing was downloaded")
        shutil.move(files[0], final_path)
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


with open(LIST_FILE, newline="", encoding="utf-8") as f:
    videos = list(csv.DictReader(f))

failed = []

for i, row in enumerate(videos, start=1):
    folder = os.path.join(VIDEOS_DIR, row["sign"])
    os.makedirs(folder, exist_ok=True)
    final_path = os.path.join(folder, row["video_file"])

    # remove the folders if re-run
    if os.path.isdir(final_path):
        shutil.rmtree(final_path)

    # skip the videos that are already downloaded, so it can be run again
    if os.path.isfile(final_path):
        continue

    # try a few times, in case the connection fails for a moment
    for attempt in range(1, TRIES + 1):
        try:
            download(row["video_file"], final_path)
            print(f"{i}/{len(videos)} {row['sign']}: {row['video_file']}")
            break
        except Exception as error:
            if attempt == TRIES:
                failed.append(row["video_file"])
                print(f"{i}/{len(videos)} failed: {row['video_file']} ({error})")
            else:
                time.sleep(2)

print("\nDone. Failed:", len(failed))
for name in failed:
    print("  " + name)