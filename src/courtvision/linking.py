"""Join player tracks that broke apart.

The tracker predicts motion in image coordinates, so when the camera pans or players
crowd together it loses a player and starts a new track id for them a moment later. Here
a track that ends is joined to one that starts soon after, if it is on the same team and
the player could have run from where the first track ended to where the second starts
(measured on the court, so camera pans do not matter).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np


@dataclass
class _End:
    t: float                     # time of the first/last observation
    court: np.ndarray | None     # feet on the court (ft), if the frame was mapped
    image: np.ndarray            # feet in the image (px)
    height: float                # box height (px)


def _feet(xyxy: np.ndarray) -> np.ndarray:
    return np.array([(xyxy[0] + xyxy[2]) / 2, xyxy[3]], dtype=float)


def track_ends(frames: Sequence[Any]) -> dict[int, tuple[_End, _End]]:
    """First and last observation of every track in the frame records."""
    from .court import to_court

    ends: dict[int, list[_End]] = {}
    for f in frames:
        for xyxy, tid in zip(f.player_xyxy, f.player_track_ids):
            feet = _feet(xyxy)
            court = None
            if f.court_H is not None:
                court = to_court(feet[None], np.asarray(f.court_H))[0]
            end = _End(float(f.t), court, feet, float(xyxy[3] - xyxy[1]))
            tid = int(tid)
            if tid in ends:
                ends[tid][1] = end
            else:
                ends[tid] = [end, end]
    return {t: (a, b) for t, (a, b) in ends.items()}


def link_tracks(
    frames: Sequence[Any],
    teams: dict[int, int],
    max_gap_s: float = 4.0,
    max_speed_ftps: float = 20.0,
    slack_ft: float = 4.0,
) -> dict[int, int]:
    """Map each track id to the id of the track chain it belongs to.

    A track may continue another that ended at most `max_gap_s` earlier, on the same team
    (`teams`: track id -> color group), if the gap between them is coverable at
    `max_speed_ftps` plus `slack_ft` for detection jitter. Each track continues at most
    one and is continued by at most one; the closest fits are joined first. Without
    court positions, only gaps up to 1 s are joined, by image distance in box heights.
    """
    ends = track_ends(frames)
    candidates = []
    for a, (_, a_last) in ends.items():
        for b, (b_first, _) in ends.items():
            if a == b or teams.get(a) != teams.get(b):
                continue
            gap = b_first.t - a_last.t
            if not 0 < gap <= max_gap_s:
                continue
            if a_last.court is not None and b_first.court is not None:
                dist = float(np.linalg.norm(b_first.court - a_last.court))
                reach = slack_ft + max_speed_ftps * gap
            elif gap <= 1.0:
                size = max(a_last.height, b_first.height, 1.0)
                dist = float(np.linalg.norm(b_first.image - a_last.image)) / size
                reach = 0.5 + 1.5 * gap          # box heights
            else:
                continue
            if dist <= reach:
                candidates.append((dist / reach + gap / max_gap_s, a, b))

    successor: dict[int, int] = {}
    predecessor: dict[int, int] = {}
    for _, a, b in sorted(candidates):
        if a not in successor and b not in predecessor:
            successor[a] = b
            predecessor[b] = a

    chain: dict[int, int] = {}
    for tid in sorted(ends):
        if tid in predecessor:
            continue
        node = tid
        while True:              # times increase along a chain, so it cannot loop
            chain[node] = tid
            if node not in successor:
                break
            node = successor[node]
    return chain


def relabel_frames(frames: Sequence[Any], chain: dict[int, int]) -> None:
    """Replace track ids in the frame records with their chain ids, in place."""
    for f in frames:
        if len(f.player_track_ids):
            f.player_track_ids = np.array([chain.get(int(t), int(t))
                                           for t in f.player_track_ids], dtype=int)
