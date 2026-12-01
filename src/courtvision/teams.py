"""Split player tracks into two teams by jersey color.

Each detection gets a jersey color: the median Lab color of the chest, ignoring pixels
that match the floor right under the player's feet (small boxes are mostly floor and
background) and very dark pixels. Teams differ mainly in hue (red vs white), while
brightness changes with lighting, so brightness is down-weighted when grouping.
All detections are split into two color groups, and each track joins the group most of
its detections fall in.
"""

from __future__ import annotations

import numpy as np

L_WEIGHT = 0.3          # weight of brightness (L) vs color (a, b) when grouping
FLOOR_DISTANCE = 18.0   # Lab distance below which a chest pixel counts as floor
MAX_PER_TRACK = 30      # detections per track used to fit the groups


def torso_crop(frame: np.ndarray, xyxy: np.ndarray) -> np.ndarray:
    """Chest area of a player box: 15-45% down, middle 40% across."""
    h_img, w_img = frame.shape[:2]
    x1, y1, x2, y2 = np.clip(xyxy, 0, [w_img, h_img, w_img, h_img]).astype(int)
    w, h = x2 - x1, y2 - y1
    return frame[y1 + int(0.15 * h): y1 + int(0.45 * h), x1 + int(0.3 * w): x2 - int(0.3 * w)]


def floor_sample(frame: np.ndarray, xyxy: np.ndarray) -> np.ndarray:
    """The floor right under a player's feet."""
    h_img, w_img = frame.shape[:2]
    x1, y1, x2, y2 = np.clip(xyxy, 0, [w_img, h_img, w_img, h_img]).astype(int)
    strip = max(3, int(0.08 * (y2 - y1)))
    return frame[y2: min(y2 + strip, h_img), x1:x2]


def jersey_color(frame: np.ndarray, xyxy: np.ndarray) -> np.ndarray | None:
    """Jersey color of one detection in Lab (OpenCV 0-255 scale), or None if no pixels."""
    import cv2

    chest = torso_crop(frame, xyxy)
    if chest.size == 0:
        return None
    px = cv2.cvtColor(chest, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    keep = px[:, 0] > 40
    floor = floor_sample(frame, xyxy)
    if floor.size:
        floor_lab = np.median(cv2.cvtColor(floor, cv2.COLOR_BGR2LAB).reshape(-1, 3), axis=0)
        keep &= np.linalg.norm(px - floor_lab, axis=1) > FLOOR_DISTANCE
    if keep.sum() >= 10:
        px = px[keep]
    return np.median(px, axis=0)


def cluster_teams(
    features_by_track: dict[int, list[np.ndarray]]
) -> tuple[dict[int, int], np.ndarray]:
    """Assign each track to color group 0 or 1.

    Returns (track id -> group, (2, 3) mean jersey color of each group in Lab). The user
    then says which group is which team.
    """
    tracks = {t: [f for f in feats if f is not None] for t, feats in features_by_track.items()}
    tracks = {t: feats for t, feats in tracks.items() if feats}
    if not tracks:
        return {}, np.zeros((2, 3))
    weight = np.array([L_WEIGHT, 1.0, 1.0])

    fit = np.vstack([np.stack(feats[:: max(1, len(feats) // MAX_PER_TRACK)])
                     for feats in tracks.values()])
    if len(fit) < 2 or np.allclose(fit, fit[0]):
        return {t: 0 for t in tracks}, np.stack([fit.mean(axis=0)] * 2)

    from sklearn.cluster import KMeans

    km = KMeans(n_clusters=2, n_init=10, random_state=0).fit(fit * weight)
    labels: dict[int, int] = {}
    members: list[list[np.ndarray]] = [[], []]
    for t, feats in tracks.items():
        votes = np.bincount(km.predict(np.stack(feats) * weight), minlength=2)
        labels[t] = int(votes.argmax())
        members[labels[t]].extend(feats)
    colors = np.stack([np.median(np.stack(m), axis=0) if m else fit.mean(axis=0)
                       for m in members])
    return labels, colors


def lab_to_bgr(lab: np.ndarray) -> tuple[int, int, int]:
    """Convert one Lab color (OpenCV 0-255 scale) to a BGR tuple for drawing."""
    import cv2

    px = np.clip(np.asarray(lab, dtype=float), 0, 255).astype(np.uint8).reshape(1, 1, 3)
    b, g, r = cv2.cvtColor(px, cv2.COLOR_LAB2BGR)[0, 0]
    return int(b), int(g), int(r)
