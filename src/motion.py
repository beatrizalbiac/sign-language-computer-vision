import numpy as np

START_SPEED = 0.03   # hand speed (in hand sizes per frame) above which we say it's moving
STOP_SPEED = 0.015   # and below which it's still again, lower than START so it doesn't flicker
START_FRAMES = 3     # moving for this many frames in a row starts a sign
STOP_FRAMES = 8      # still for this many frames in a row ends it
PRE_FRAMES = 4       # frames kept from before the movement started, so the start of the sign isn't cut
MIN_LENGTH = 10      # shorter movements are ignored
MAX_LENGTH = 90      # about 3 seconds, after that the sign is cut anyway


class Segment:
    # just the part of a track that belongs to one sign, with the same .points and .states as a track
    def __init__(self, track, first, last):
        frames = [f for f in range(first, last + 1) if f in track.states]
        self.points = {f: track.points.get(f) for f in frames}
        self.states = {f: track.states[f] for f in frames}


def hand_speed(track, frame):
    """How fast the hand moves in this frame, using the Kalman velocity, divided by the hand size."""
    state = track.states[frame]
    size = max(state[2], state[3]) or 1
    return float(np.hypot(state[4], state[5]) / size)


class SignSegmenter:
    """Watches the hand speed and cuts out the frames where a moving sign happens."""
    def __init__(self):
        self.recording = False
        self.start = None
        self.moving_count = 0
        self.still_count = 0
        self.last_moving = None

    def reset(self):
        self.__init__()

    def update(self, track, frame):
        """Call once per frame. Returns a finished Segment when a sign ends, otherwise None."""
        speed = hand_speed(track, frame)

        if not self.recording:
            self.moving_count = self.moving_count + 1 if speed > START_SPEED else 0
            if self.moving_count >= START_FRAMES:
                self.recording = True
                self.start = frame - START_FRAMES - PRE_FRAMES + 1
                self.last_moving = frame
                self.still_count = 0
            return None

        if speed > STOP_SPEED:
            self.last_moving = frame
            self.still_count = 0
        else:
            self.still_count += 1

        too_long = frame - self.start >= MAX_LENGTH
        if self.still_count >= STOP_FRAMES or too_long:
            return self.finish(track)
        return None

    def finish(self, track):
        """Ends the current sign (also used when the hand disappears). None if it was too short."""
        if not self.recording:
            return None
        start, end = self.start, self.last_moving + 2
        self.reset()
        if end - start + 1 < MIN_LENGTH:
            return None
        return Segment(track, start, end)