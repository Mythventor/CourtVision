"""End-to-end pipeline: video -> tracks -> teams/numbers -> event log.

Stage 1 (`run_tracking`) is the expensive GPU pass over the video. Its result is saved
to disk (`TrackingResult.save`) so rendering and event detection can be re-run without it.
Stage 2 (`build_event_log`) is cheap and can be re-run after the user confirms which
color cluster is which team.
"""

from __future__ import annotations

import gzip
import json
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .events import EventLog
from .jersey import JerseyVoter, read_number
from .linking import link_tracks, relabel_frames, track_ends
from .possession import FrameRecord, detect_events
from .teams import cluster_teams, jersey_color, torso_crop
from .video import VideoMeta, iter_frames, video_meta

Progress = Callable[[float, str], None]
CACHE_VERSION = 1


@dataclass
class TrackingResult:
    meta: VideoMeta
    video: str = ""               # the file the frames were read from (maybe a 720p proxy)
    start_s: float = 0.0
    end_s: float | None = None
    source: str = ""              # the original video
    offset_s: float = 0.0         # time in `source` of `video`'s time 0 (proxy start)
    frames: list[FrameRecord] = field(default_factory=list)
    clusters: dict[int, int] = field(default_factory=dict)  # track id -> color cluster 0/1
    cluster_colors: np.ndarray = field(default_factory=lambda: np.zeros((2, 3)))  # Lab
    numbers: dict[int, int | None] = field(default_factory=dict)  # track id -> jersey number
    court_spec: dict[str, float] = field(default_factory=dict)  # court used for the mapping
    stats: dict[str, Any] = field(default_factory=dict)  # run time, frames, court coverage

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "version": CACHE_VERSION, "video": self.video, "meta": asdict(self.meta),
            "start_s": self.start_s, "end_s": self.end_s,
            "source": self.source, "offset_s": self.offset_s,
            "frames": [f.to_json() for f in self.frames],
            "clusters": {str(k): v for k, v in self.clusters.items()},
            "cluster_colors": np.asarray(self.cluster_colors).tolist(),
            "numbers": {str(k): v for k, v in self.numbers.items()},
            "court_spec": self.court_spec,
            "stats": self.stats,
        }
        tmp = path.with_suffix(path.suffix + ".tmp")
        with gzip.open(tmp, "wt", encoding="utf-8") as f:
            json.dump(data, f)
        tmp.replace(path)  # never leave a half-written cache behind

    @classmethod
    def load(cls, path: str | Path) -> "TrackingResult":
        with gzip.open(path, "rt", encoding="utf-8") as f:
            data = json.load(f)
        if data.get("version") != CACHE_VERSION:
            raise ValueError(f"Tracking cache {path} has an old format; reprocess the video")
        return cls(
            meta=VideoMeta(**data["meta"]), video=data["video"],
            start_s=data["start_s"], end_s=data["end_s"],
            source=data.get("source", data["video"]), offset_s=data.get("offset_s", 0.0),
            frames=[FrameRecord.from_json(f) for f in data["frames"]],
            clusters={int(k): v for k, v in data["clusters"].items()},
            cluster_colors=np.asarray(data["cluster_colors"], dtype=float),
            numbers={int(k): v for k, v in data["numbers"].items()},
            court_spec=data.get("court_spec", {}),
            stats=data.get("stats", {}),
        )


def run_tracking(
    video_path: str | Path,
    config: dict[str, Any],
    progress: Progress | None = None,
    read_jerseys: bool = False,
    start_s: float = 0.0,
    end_s: float | None = None,
    detector=None,
    court_mapper=None,
    court_spec=None,
    drop_off_court: bool | None = None,
) -> TrackingResult:
    """Detect and track players/ball/hoop, map the court, collect jersey colors.

    `detector` defaults to the Roboflow model from the config. `court_mapper` maps a frame
    to an image -> court homography (e.g. a CalibratedCourtMapper); by default it is the
    court keypoint model when `court.method` is "model", otherwise none (no 2D panel).
    `court_spec` is the court the mapper maps onto. `drop_off_court` drops boxes whose
    feet map off the court (default: `court.drop_off_court`; "auto" means only with a
    manual court setup, which the user checked). Tests pass fakes. Jersey reading is off
    until `jersey.read_number` is implemented.
    """
    from .court import CourtMapper, CourtSpec
    from .tracking import make_tracker

    stride = config["video"]["frame_stride"]
    every_n = max(1, config["court"].get("every_n", 1))
    meta = video_meta(video_path)
    if detector is None:
        from .detection import Detector

        detector = Detector(config["detection"])
    if court_mapper is None:
        if config["court"].get("method", "manual") == "model":
            court_mapper = CourtMapper(config["court"])
        else:
            def court_mapper(frame):  # no calibration: no court mapping
                return None
    tracker = make_tracker(config["tracking"], frame_rate=meta.fps / stride)

    end = min(end_s, meta.duration) if end_s else meta.duration
    result = TrackingResult(meta=meta, video=str(video_path), start_s=start_s, end_s=end)
    colors: dict[int, list[np.ndarray]] = defaultdict(list)
    jerseys = JerseyVoter(config["jersey"]["min_votes"])
    span = max(end - start_s, 1e-6)
    started = time.time()
    H = None

    court = court_spec or CourtSpec.from_config(config["court"])
    if drop_off_court is None:
        setting = config["court"].get("drop_off_court", "auto")
        # auto: only with a manual court setup (a wrong mapping would drop real players)
        drop_off_court = court_spec is not None if setting == "auto" else bool(setting)
    slack = config["court"].get("off_court_slack_ft", 2.0)
    bottom_margin = config["detection"].get("bottom_margin", 0.01)
    max_size = (config["detection"].get("max_height_ft", 9.5),
                config["detection"].get("max_width_ft", 7.0))
    dropped = {"cut_off": 0, "too_big": 0, "off_court": 0}
    timing = defaultdict(float)   # seconds spent per stage
    clock = time.perf_counter

    frames_iter = iter(iter_frames(video_path, stride, start_s, end))
    n = -1
    while True:
        t0 = clock()
        try:
            idx, t, frame = next(frames_iter)
        except StopIteration:
            break
        n += 1
        t1 = clock()
        dets = detector(frame)
        t2 = clock()
        if n % every_n == 0:
            H = court_mapper(frame)
        t3 = clock()
        candidates = dets.players
        if len(candidates):
            keep = feet_visible(candidates.xyxy, frame.shape[0], bottom_margin)
            dropped["cut_off"] += int((~keep).sum())
            size_ok = plausible_size(candidates.xyxy, frame.shape[0], H, *max_size)
            dropped["too_big"] += int((keep & ~size_ok).sum())
            keep &= size_ok
            if H is not None and drop_off_court:
                on_court = feet_on_court(candidates.xyxy, H, court, slack)
                dropped["off_court"] += int((keep & ~on_court).sum())
                keep &= on_court
            candidates = candidates[keep]
        players = tracker(candidates)
        track_ids = players.tracker_id if players.tracker_id is not None else np.zeros(0, int)

        for xyxy, track_id in zip(players.xyxy, track_ids):
            colors[int(track_id)].append(jersey_color(frame, xyxy))
            if read_jerseys:
                jerseys.add(int(track_id), read_number(torso_crop(frame, xyxy)))
        t4 = clock()
        timing["decode"] += t1 - t0
        timing["detection"] += t2 - t1
        timing["court"] += t3 - t2
        timing["tracking"] += t4 - t3

        ball = None
        if len(dets.ball):
            ball = dets.ball.xyxy[int(np.argmax(dets.ball.confidence))]
        result.frames.append(
            FrameRecord(
                frame=idx, t=t,
                player_xyxy=players.xyxy, player_track_ids=track_ids,
                ball_xyxy=ball, hoop_xyxy=dets.hoop.xyxy, referee_xyxy=dets.referees.xyxy,
                court_H=H,
            )
        )
        if progress and n % 10 == 0:
            fps = (n + 1) / max(time.time() - started, 1e-6)
            progress((t - start_s) / span,
                     f"Tracking {t - start_s:.0f}s / {span:.0f}s of video ({fps:.1f} frames/s)")

    teams, _ = cluster_teams(colors)
    tracks_before = len(teams)
    link = config["tracking"]
    chain = link_tracks(result.frames, teams,
                        max_gap_s=link.get("link_max_gap_s", 4.0),
                        max_speed_ftps=link.get("link_max_speed_ftps", 20.0),
                        slack_ft=link.get("link_slack_ft", 4.0))
    relabel_frames(result.frames, chain)
    joined: dict[int, list[np.ndarray]] = defaultdict(list)
    for tid, feats in colors.items():
        joined[chain.get(tid, tid)].extend(feats)
    result.clusters, result.cluster_colors = cluster_teams(joined)
    result.numbers = {}
    for tid, number in jerseys.assignments().items():
        if number is not None or chain.get(tid, tid) not in result.numbers:
            result.numbers[chain.get(tid, tid)] = number
    result.court_spec = court.to_dict()
    elapsed = time.time() - started
    frames = len(result.frames)
    result.stats = {
        "frames": frames,
        "seconds": round(elapsed, 1),
        "frames_per_second": round(frames / elapsed, 2) if elapsed else None,
        "tracks": len(result.clusters),
        "tracks_before_joining": tracks_before,
        "tracks_over_10s": sum(last.t - first.t > 10
                               for first, last in track_ends(result.frames).values()),
        "court_mapped": round(sum(f.court_H is not None for f in result.frames) / frames, 3)
        if frames else 0.0,
        "ball_found": round(sum(f.ball_xyxy is not None for f in result.frames) / frames, 3)
        if frames else 0.0,
        "dropped": dropped,
        # milliseconds per analyzed frame, per stage
        "ms_per_frame": {k: round(1000 * v / frames, 1) for k, v in timing.items()}
        if frames else {},
        "detector_device": getattr(detector, "device", None),
    }
    return result


def pixels_per_foot(points: np.ndarray, H: np.ndarray) -> np.ndarray:
    """Image scale (pixels per foot) at floor points, across the camera's view.

    Maps each point to the court, steps 1 ft along both court axes and back to the image,
    and takes the larger of the two stretches (the direction not foreshortened by the
    camera's tilt). A standing person at that spot is about this many pixels per foot
    tall. NaN where the mapping is unusable (e.g. points near the horizon).
    """
    import cv2

    from .court import to_court

    try:
        H_inv = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return np.full(len(points), np.nan)
    c = to_court(points, H)
    steps = np.concatenate([c, c + [1.0, 0.0], c + [0.0, 1.0]]).reshape(-1, 1, 2)
    img = cv2.perspectiveTransform(steps.astype(np.float64), H_inv).reshape(3, -1, 2)
    J = np.stack([img[1] - img[0], img[2] - img[0]], axis=2)        # (N, 2, 2)
    with np.errstate(invalid="ignore"):
        scale = np.linalg.svd(J, compute_uv=False)[:, 0]
    scale[~np.isfinite(scale) | (scale <= 0)] = np.nan
    return scale


def plausible_size(
    xyxy: np.ndarray, frame_height: int, H: np.ndarray | None = None,
    max_height_ft: float = 9.5, max_width_ft: float = 7.0,
) -> np.ndarray:
    """Mask of boxes that are not far bigger than a person standing where the box is.

    With a court mapping, the box size is converted to feet at the box's feet, so players
    near the camera (big in the image) and far away (small) are judged alike; this drops
    e.g. one box around a curtain and the scorer's table. The limits leave room for
    jumps, raised arms and two players in one box. Without a mapping, only boxes taller
    than 60% of the frame are dropped.
    """
    w = xyxy[:, 2] - xyxy[:, 0]
    h = xyxy[:, 3] - xyxy[:, 1]
    keep = h <= 0.6 * frame_height
    if H is not None and len(xyxy):
        feet = np.column_stack([(xyxy[:, 0] + xyxy[:, 2]) / 2, xyxy[:, 3]])
        ppf = pixels_per_foot(feet, H)
        known = np.isfinite(ppf)
        too_big = np.zeros(len(xyxy), bool)
        too_big[known] = ((h[known] > max_height_ft * ppf[known])
                          | (w[known] > max_width_ft * ppf[known]))
        keep &= ~too_big
    return keep


def feet_visible(xyxy: np.ndarray, frame_height: int, margin: float) -> np.ndarray:
    """Mask of boxes that end above the bottom edge of the frame.

    A box cut off by the bottom edge (e.g. a spectator's head in the foreground) has no
    visible feet, so its court position cannot be known.
    """
    return xyxy[:, 3] < frame_height * (1 - margin)


def feet_on_court(xyxy: np.ndarray, H: np.ndarray, court, slack_ft: float) -> np.ndarray:
    """Mask of boxes whose bottom-center (the feet) maps onto the court, with some slack.

    Drops false boxes on walls or the ceiling and people well off the court. People just
    past a line (e.g. a bench right at the sideline) can still pass.
    """
    from .court import to_court

    feet = np.column_stack([(xyxy[:, 0] + xyxy[:, 2]) / 2, xyxy[:, 3]])
    x, y = to_court(feet, H).T
    return ((x >= -slack_ft) & (x <= court.length + slack_ft)
            & (y >= -slack_ft) & (y <= court.width + slack_ft))


def build_event_log(
    tracking: TrackingResult, cluster_to_team: dict[int, str]
) -> EventLog:
    """Turn tracking output into an event log, given which color cluster is which team."""
    track_team = {t: cluster_to_team[c] for t, c in tracking.clusters.items()}
    events = detect_events(tracking.frames, track_team, tracking.numbers)
    return EventLog(
        teams=list(cluster_to_team.values()),
        duration=tracking.meta.duration,
        events=events,
        source="cv",
    )
