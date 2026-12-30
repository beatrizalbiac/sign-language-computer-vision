import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

IOU_GATE = 0.2   # if two boxes overlap less than this we don't even consider matching them
MAX_MISSED = 10  # num of frames a track can go without a detection before it gets deleted


def box_from_points(points):
    """Box around the 21 points of a hand, as (center x, center y, width, height)."""
    xs = [x for x, y in points]
    ys = [y for x, y in points]
    w = max(xs) - min(xs)
    h = max(ys) - min(ys)
    return np.array([min(xs) + w / 2, min(ys) + h / 2, w, h], dtype=np.float32)


def iou(a, b):
    # boxes come as center + size, so first turn them into corners
    ax1, ay1, ax2, ay2 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx1, by1, bx2, by2 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    inter_w = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    inter_h = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = inter_w * inter_h
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


class HandTrack:
    """One hand followed with a Kalman filter. State is the box plus how fast it changes (8 values)."""

    def __init__(self, box, points, frame):
        self.kf = cv2.KalmanFilter(8, 4)

        # constant velocity, next position = current position + speed
        self.kf.transitionMatrix = np.eye(8, dtype=np.float32)
        for i in range(4):
            self.kf.transitionMatrix[i, i + 4] = 1

        self.kf.measurementMatrix = np.eye(4, 8, dtype=np.float32)  # picks the box out of the state
        self.kf.processNoiseCov = np.eye(8, dtype=np.float32) * 0.5    # Q
        self.kf.measurementNoiseCov = np.eye(4, dtype=np.float32) * 4  # R, a couple of pixels of jitter
        self.kf.errorCovPost = np.diag([10, 10, 10, 10, 100, 100, 100, 100]).astype(np.float32)

        # starts where the hand was first seen, standing still
        self.kf.statePost = np.concatenate([box, np.zeros(4, dtype=np.float32)]).reshape(8, 1)
        # without these two OpenCV messes up the first update (found out the hard way)
        self.kf.statePre = self.kf.statePost.copy()
        self.kf.errorCovPre = self.kf.errorCovPost.copy()

        self.missed = 0
        self.points = {frame: points}   # 21 points per frame, None when the hand wasn't found
        self.states = {frame: self.kf.statePost[:, 0].copy()}
        self.predicted_box = box

    def predict(self):
        state = self.kf.predict()
        self.predicted_box = state[:4, 0].copy()
        return self.predicted_box

    def update(self, box, points, frame):
        self.kf.correct(box.reshape(4, 1))
        self.points[frame] = points
        self.states[frame] = self.kf.statePost[:, 0].copy()
        self.missed = 0

    def mark_missed(self, frame):
        # nothing detected, so all we have is the prediction
        self.points[frame] = None
        self.states[frame] = self.kf.statePre[:, 0].copy()
        self.missed += 1


class HandTracker:
    """Follows every hand in a video (predict, match with the new detections, update, clean up)."""

    def __init__(self):
        self.tracks = []      # hands we're currently following
        self.finished = []    # lost ones, kept because one of them might be the signing hand

    def step(self, hands, frame):
        boxes = [box_from_points(p) for p in hands]
        predicted = [t.predict() for t in self.tracks]

        # cost is 1 - IoU, and anything under the gate gets a huge cost so it never wins
        matches = []
        if self.tracks and boxes:
            cost = np.ones((len(self.tracks), len(boxes)))
            for i, pb in enumerate(predicted):
                for j, db in enumerate(boxes):
                    overlap = iou(pb, db)
                    cost[i, j] = 1 - overlap if overlap >= IOU_GATE else 1e6
            rows, cols = linear_sum_assignment(cost)  # Hungarian algorithm
            matches = [(r, c) for r, c in zip(rows, cols) if cost[r, c] < 1e6]

        matched_tracks = {r for r, c in matches}
        matched_boxes = {c for r, c in matches}

        for r, c in matches:
            self.tracks[r].update(boxes[c], hands[c], frame)
        for i, track in enumerate(self.tracks):
            if i not in matched_tracks:
                track.mark_missed(frame)

        # a detection nobody claimed is probably a new hand
        for j, box in enumerate(boxes):
            if j not in matched_boxes:
                self.tracks.append(HandTrack(box, hands[j], frame))

        alive = []
        for track in self.tracks:
            (self.finished if track.missed > MAX_MISSED else alive).append(track)
        self.tracks = alive

    def signing_track(self, min_frames=10):
        """Picks the hand that moves the most, the other one is usually just resting."""
        best, best_score = None, -1
        for track in self.tracks + self.finished:
            # a track that shows up in just a few frames is probably a false detection
            detected = sum(1 for p in track.points.values() if p is not None)
            if detected < min_frames:
                continue

            states = [track.states[f] for f in sorted(track.states)]
            # divide by the hand size so a hand close to the camera doesn't win by default
            size = np.mean([max(s[2], s[3]) for s in states]) or 1
            speed = sum(np.hypot(s[4], s[5]) for s in states) / size
            if speed > best_score:
                best, best_score = track, speed
        return best