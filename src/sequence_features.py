import numpy as np
from features import normalize_hand

SEQUENCE_LENGTH = 20  # videos have different lengths, so every sign gets squeezed or stretched to 20 frames

def sequence_from_track(track):
    """Turns the signing hand's track into a (20, 44) array, or None if there isn't enough."""
    frames = sorted(f for f, p in track.points.items() if p is not None)
    if len(frames) < 2:
        return None
    first, last = frames[0], frames[-1]
    all_frames = list(range(first, last + 1))

    # 42 values for the hand shape, normalized like in the alphabet classifier
    shapes = np.array([normalize_hand(track.points[f]) for f in frames])

    # 2 more for where the hand is compared to the start, that's what separates signs with the same shape.
    # Kalman has a position for every frame, even the ones where the hand was lost
    states = np.array([track.states[f] for f in all_frames])
    size = np.mean(np.maximum(states[:, 2], states[:, 3])) or 1
    movement = (states[:, :2] - states[0, :2]) / size

    # resample to 20 frames, interpolating over the gaps where MediaPipe missed the hand
    new_times = np.linspace(first, last, SEQUENCE_LENGTH)
    shape_seq = np.stack([np.interp(new_times, frames, shapes[:, i])
                          for i in range(shapes.shape[1])], axis=1)
    move_seq = np.stack([np.interp(new_times, all_frames, movement[:, i])
                         for i in range(2)], axis=1)
    return np.concatenate([shape_seq, move_seq], axis=1).astype(np.float32)

def mirror_sequence(seq):
    # flips the sign left to right, which is basically the same sign done by a left-handed person.
    # x values are the even columns of the hand shape, plus column 42 for the movement
    flipped = seq.copy()
    flipped[:, 0:42:2] *= -1
    flipped[:, 42] *= -1
    return flipped