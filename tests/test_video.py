"""Video pipeline tests on a synthetic clip with fake models (no GPU or Roboflow needed)."""

import os
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
sv = pytest.importorskip("supervision")

from courtvision.config import load_config, merge  # noqa: E402
from courtvision.court import CourtCanvas, CourtSpec, homography_from_keypoints, to_court  # noqa: E402
from courtvision.detection import split_roles  # noqa: E402
from courtvision.library import describe_folder, list_videos  # noqa: E402
from courtvision.pipeline import TrackingResult  # noqa: E402
from courtvision.possession import FrameRecord  # noqa: E402
from courtvision.processing import process_video  # noqa: E402
from courtvision.render import fill_ball_gaps, interpolate  # noqa: E402

W, H, FPS, N = 320, 240, 10, 40
RED, BLUE, ORANGE = (0, 0, 220), (220, 0, 0), (0, 140, 255)


def make_clip(path: Path) -> Path:
    """Two 'players' (red, blue) crossing the frame and an orange 'ball'."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    for i in range(N):
        img = np.full((H, W, 3), 128, np.uint8)
        cv2.rectangle(img, (20 + 4 * i, 100), (50 + 4 * i, 160), RED, -1)
        cv2.rectangle(img, (270 - 4 * i, 60), (300 - 4 * i, 120), BLUE, -1)
        if i % 5 != 3:  # ball missing on some frames
            cv2.circle(img, (160, 30 + 3 * i), 5, ORANGE, -1)
        writer.write(img)
    writer.release()
    return path


class FakeDetector:
    """Finds the colored shapes by color, like a detector would."""

    classes = {"player": ["player"], "ball": ["ball"], "hoop": ["rim"], "referee": ["referee"]}

    def __call__(self, frame):
        boxes, names = [], []
        for color, name in ((RED, "player"), (BLUE, "player"), (ORANGE, "ball")):
            mask = cv2.inRange(frame, np.clip(np.array(color) - 40, 0, 255),
                               np.clip(np.array(color) + 40, 0, 255))
            ys, xs = np.nonzero(mask)
            if len(xs) > 10:
                boxes.append([xs.min(), ys.min(), xs.max(), ys.max()])
                names.append(name)
        dets = sv.Detections(
            xyxy=np.asarray(boxes, dtype=float).reshape(-1, 4),
            confidence=np.full(len(boxes), 0.9),
            class_id=np.zeros(len(boxes), dtype=int),
            data={"class_name": np.asarray(names)},
        )
        return split_roles(dets, self.classes)


# Image pixels -> court feet: the whole frame is the whole court
H_FAKE = np.diag([94 / W, 50 / H, 1.0])


@pytest.fixture
def config(tmp_path):
    return merge(load_config(), {
        "output_dir": str(tmp_path / "outputs"),
        "video": {"frame_stride": 2, "proxy": False},
        # H_FAKE is a top-down toy mapping: its 60 px "players" would be ~18 ft tall
        "detection": {"max_height_ft": 100, "max_width_ft": 100},
        "court": {"every_n": 1, "template": [[0, 0], [94, 0], [94, 50], [0, 50]]},
        "render": {"width": 320, "panel_width": 240},
    })


def test_process_video_end_to_end(tmp_path, config):
    clip = make_clip(tmp_path / "game_q1.mp4")
    result = process_video(clip, config, detector=FakeDetector(), court_mapper=lambda f: H_FAKE)

    tr = result.tracking
    assert len(tr.frames) == N // 2
    assert tr.stats["tracks"] == 2
    assert sorted(tr.clusters.values()) == [0, 1]        # red and blue on different teams
    assert tr.stats["court_mapped"] == 1.0
    assert 0.5 < tr.stats["ball_found"] < 1.0

    # cache round trip
    loaded = TrackingResult.load(result.folder / "tracks.json.gz")
    assert len(loaded.frames) == len(tr.frames) and loaded.clusters == tr.clusters
    np.testing.assert_allclose(loaded.frames[3].court_H, H_FAKE)

    # rendered video has every source frame, at the output size
    cap = cv2.VideoCapture(str(result.video))
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ok, first = cap.read()
    cap.release()
    assert ok and frames >= N - 2
    assert first.shape[1] == 320 + 240

    # second run reuses the saved tracks
    again = process_video(clip, config, detector=FakeDetector(), court_mapper=lambda f: H_FAKE)
    assert again.reused


def test_time_range_and_job_folder(tmp_path, config):
    clip = make_clip(tmp_path / "clip.mp4")
    result = process_video(clip, config, start_s=1.0, end_s=3.0,
                           detector=FakeDetector(), court_mapper=lambda f: None)
    assert result.folder.name == "clip_1-3"
    assert all(1.0 <= f.t < 3.0 for f in result.tracking.frames)
    assert result.tracking.stats["court_mapped"] == 0.0


def test_homography_from_keypoints_recovers_mapping():
    true_H = np.array([[0.2, 0.01, -5], [0.0, 0.25, -3], [0.0, 0.0005, 1]])
    court = np.array([[0, 0], [94, 0], [94, 50], [0, 50], [47, 25], [19, 17]], float)
    image = to_court(court, np.linalg.inv(true_H))  # project court points into the image
    template = [p.tolist() for p in court] + [None]
    xy = np.vstack([image, [[1, 1]]])
    conf = np.array([0.9, 0.9, 0.9, 0.9, 0.9, 0.2, 0.99])  # one low-confidence point
    H_est = homography_from_keypoints(xy, conf, template, 0.5)
    np.testing.assert_allclose(to_court(image, H_est), court, atol=1e-3)
    assert homography_from_keypoints(xy[:3], conf[:3], template, 0.5) is None


def test_interpolate_between_analyzed_frames():
    a = FrameRecord(frame=0, t=0, player_xyxy=np.array([[0, 0, 10, 10], [50, 50, 60, 60]], float),
                    player_track_ids=np.array([1, 2]), ball_xyxy=None, hoop_xyxy=np.zeros((0, 4)))
    b = FrameRecord(frame=4, t=0.4, player_xyxy=np.array([[8, 0, 18, 10]], float),
                    player_track_ids=np.array([1]), ball_xyxy=None, hoop_xyxy=np.zeros((0, 4)))
    s = interpolate(a, b, np.array([0.0, 0.0]), np.array([4.0, 8.0]), 1)
    assert s.ids == [1, 2]                      # track 2 kept until halfway
    np.testing.assert_allclose(s.boxes[0], [2, 0, 12, 10])
    np.testing.assert_allclose(s.ball, [1, 2])
    assert interpolate(a, b, None, None, 3).ids == [1]


def test_fill_ball_gaps():
    def rec(ball):
        return FrameRecord(frame=0, t=0, player_xyxy=np.zeros((0, 4)),
                           player_track_ids=np.zeros(0, int),
                           ball_xyxy=None if ball is None else np.array(ball, float),
                           hoop_xyxy=np.zeros((0, 4)))

    frames = [rec([0, 0, 2, 2]), rec(None), rec([4, 4, 6, 6]), rec(None), rec(None), rec(None),
              rec([0, 0, 2, 2])]
    filled = fill_ball_gaps(frames, max_gap=2)
    np.testing.assert_allclose(filled[1], [3, 3])
    assert filled[3] is None                    # gap of 3 is too long to fill


def test_court_canvas_draws_at_panel_size():
    canvas = CourtCanvas(CourtSpec(), 480)
    img = canvas.draw()
    assert img.shape == (canvas.height, 480, 3)
    assert canvas.px(0, 0) == (16, 16)
    assert canvas.inside(47, 25) and not canvas.inside(120, 25)


def test_list_videos_groups_by_folder(tmp_path):
    for p in ["Bulls vs Jazz/q1.mp4", "Bulls vs Jazz/q2.MOV", "Bulls vs Jazz/notes.txt",
              "Lakers vs Spurs/q1.mp4", "outputs/q1_0-end/annotated.mp4"]:
        (tmp_path / p).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / p).write_bytes(b"")
    videos = list_videos(tmp_path, exclude=tmp_path / "outputs")
    assert {g: [p.name for p in ps] for g, ps in videos.items()} == {
        "Bulls vs Jazz": ["q1.mp4", "q2.MOV"],
        "Lakers vs Spurs": ["q1.mp4"],
    }
    assert list_videos(tmp_path / "missing") == {}


def test_list_videos_follows_shortcuts(tmp_path):
    """Drive shortcuts are symbolic links in Colab; the finder must look inside them."""
    shared = tmp_path / "shared" / "FAAM_HOOPS_2026_2027_VIDEOS"
    (shared / "2026-09-26").mkdir(parents=True)
    (shared / "2026-09-26" / "game1_q1.mp4").write_bytes(b"")
    (shared / "2026-09-26" / "game2_full.MP4").write_bytes(b"")
    (shared / "2026-10-03").mkdir()
    (shared / "2026-10-03" / "q1.mov").write_bytes(b"")
    root = tmp_path / "court vision"
    root.mkdir()
    try:
        os.symlink(shared, root / "FAAM_HOOPS_2026_2027_VIDEOS", target_is_directory=True)
        os.symlink(root, shared / "loop", target_is_directory=True)  # must not recurse forever
    except (OSError, NotImplementedError):
        pytest.skip("creating symbolic links is not allowed here")

    videos = list_videos(root)
    assert {g: [p.name for p in ps] for g, ps in videos.items()} == {
        "FAAM_HOOPS_2026_2027_VIDEOS/2026-09-26": ["game1_q1.mp4", "game2_full.MP4"],
        "FAAM_HOOPS_2026_2027_VIDEOS/2026-10-03": ["q1.mov"],
    }
    assert any("shortcut" in line for line in describe_folder(root))


# --- court template, off-court filter, 720p copy --------------------------------

# Confident keypoints (x, y in pixels) from a real FAAM frame (Aces vs Fever, t=120 s)
FAAM_KEYPOINTS = {0: (622, 1199), 1: (525, 1224), 6: (164, 1596), 7: (1411, 1278),
                  9: (1440, 1528), 10: (1253, 1685), 11: (1051, 1864), 12: (2326, 1285),
                  13: (2082, 1733)}


def _faam_homography():
    template = load_config()["court"]["template"]
    xy = np.zeros((33, 2))
    conf = np.zeros(33)
    for i, p in FAAM_KEYPOINTS.items():
        xy[i], conf[i] = p, 0.9
    return homography_from_keypoints(xy, conf, template, 0.5), template


def test_default_template_fits_real_faam_keypoints():
    H, template = _faam_homography()
    assert len(template) == 33
    idx = list(FAAM_KEYPOINTS)
    mapped = to_court(np.array([FAAM_KEYPOINTS[i] for i in idx], float), H)
    err = np.linalg.norm(mapped - np.array([template[i] for i in idx]), axis=1)
    assert err.mean() < 1.0 and err.max() < 1.5


def test_off_court_and_cut_off_boxes_are_dropped():
    from courtvision.pipeline import feet_on_court, feet_visible

    H, _ = _faam_homography()
    boxes = np.array([
        [1200, 1300, 1300, 1600],   # player, feet near the free-throw line
        [1380, 1950, 1700, 2150],   # spectator's head cut off by the bottom edge
        [1030, 30, 1480, 400],      # false box on the ceiling
        [150, 1100, 260, 1320],     # scorer's table, just past the baseline
    ], float)
    on_court = feet_on_court(boxes, H, CourtSpec(), load_config()["court"]["off_court_slack_ft"])
    visible = feet_visible(boxes, 2160, 0.01)
    np.testing.assert_array_equal(on_court & visible, [True, False, False, False])
    assert on_court[1]              # the head alone would pass the court check...
    assert not visible[1]           # ...the bottom-edge rule catches it


def test_proxy_commands_prefer_gpu(monkeypatch):
    from courtvision import proxy

    monkeypatch.setattr(proxy, "_ffmpeg_lists", lambda: ("Hardware acceleration methods:\ncuda\n",
                                                        " V....D h264_nvenc  NVIDIA NVENC\n"))
    gpu, cpu = proxy._commands("in.mp4", "out.mp4", 60.0, 120.0, 720, 30)
    assert "-hwaccel" in gpu and "h264_nvenc" in gpu
    assert "-hwaccel" not in cpu and "libx264" in cpu
    assert gpu[gpu.index("-ss") + 1] == "60.000" and gpu[gpu.index("-t") + 1] == "120.000"
    monkeypatch.setattr(proxy, "_ffmpeg_lists", lambda: ("", ""))
    assert len(proxy._commands("in.mp4", "out.mp4", 0, None, 720, 30)) == 1


def test_process_video_with_720p_copy(tmp_path, config):
    """Runs only where ffmpeg is installed (e.g. Colab)."""
    from courtvision.proxy import ffmpeg_available

    if not ffmpeg_available():
        pytest.skip("ffmpeg not installed")
    clip = make_clip(tmp_path / "big.mp4")
    config = merge(config, {"video": {"proxy": True, "proxy_height": 120, "proxy_fps": 10}})
    result = process_video(clip, config, start_s=1.0, end_s=3.0,
                           detector=FakeDetector(), court_mapper=lambda f: H_FAKE)
    tr = result.tracking
    assert (result.folder / "source_720p.mp4").exists()
    assert tr.video.endswith("source_720p.mp4") and tr.source == str(clip)
    assert tr.offset_s == 1.0 and tr.meta.height == 120
    assert 8 <= len(tr.frames) <= 12          # 2 s at 10 fps, every 2nd frame
    assert TrackingResult.load(result.folder / "tracks.json.gz").offset_s == 1.0


def test_court_lines_drawn_into_image():
    from courtvision.court import court_polylines, draw_court_on_image

    assert len(court_polylines(CourtSpec())) == 13   # outline, half line, circle + 5 per side
    img = np.zeros((H, W, 3), np.uint8)
    draw_court_on_image(img, H_FAKE, CourtSpec(), (0, 255, 0), 1)   # court fills the frame
    green = img[:, :, 1] > 0
    assert green[:, W // 2 - 2: W // 2 + 3].any(axis=1).mean() > 0.9   # half-court line
    assert green[H // 2, :].sum() > 4                                  # circles cross the middle


# --- team colors and box filters -------------------------------------------------

WOOD, RED_JERSEY, WHITE_JERSEY = (70, 125, 185), (40, 40, 200), (215, 220, 220)   # BGR


def _player(img, x, y, jersey, w=40, h=100, rng=None):
    """A player: jersey with a dark number and skin arms, dark shorts, standing on wood."""
    cv2.rectangle(img, (x, y), (x + w, y + int(0.5 * h)), jersey, -1)                 # torso
    cv2.rectangle(img, (x + w // 3, y + int(0.2 * h)), (x + 2 * w // 3, y + int(0.35 * h)),
                  (40, 60, 30), -1)                                                    # number
    cv2.rectangle(img, (x - 6, y + 5), (x, y + int(0.45 * h)), (90, 120, 170), -1)     # arm
    cv2.rectangle(img, (x, y + int(0.5 * h)), (x + w, y + h), (40, 40, 40), -1)        # legs
    return np.array([x - 6, y, x + w, y + h], float)


def test_jersey_colors_split_red_and_white_teams():
    from courtvision.teams import cluster_teams, jersey_color, lab_to_bgr

    rng = np.random.default_rng(1)
    feats = {}
    track = 0
    for team, jersey in ((0, RED_JERSEY), (1, WHITE_JERSEY)):
        for _ in range(5):
            track += 1
            feats[track] = []
            for _ in range(6):   # several frames per track, varying lighting
                img = np.full((360, 640, 3), WOOD, np.uint8)
                shade = rng.uniform(0.75, 1.05)
                c = tuple(int(min(255, v * shade)) for v in jersey)
                box = _player(img, int(rng.integers(50, 550)), int(rng.integers(40, 200)), c)
                img = np.clip(img.astype(int) + rng.integers(-12, 12, img.shape), 0, 255).astype(np.uint8)
                feats[track].append(jersey_color(img, box))
    labels, colors = cluster_teams(feats)
    reds = {labels[t] for t in range(1, 6)}
    whites = {labels[t] for t in range(6, 11)}
    assert len(reds) == 1 and len(whites) == 1 and reds != whites
    red_bgr = lab_to_bgr(colors[reds.pop()])
    assert red_bgr[2] > red_bgr[0] + 60                 # the red team is drawn red


def _camera(position=(42.0, -20.0, 15.0), target=(42.0, 25.0, 0.0), f=1000.0):
    """Pinhole camera (court feet, z up) looking at the court: project() and image->court H."""
    K = np.array([[f, 0, 640], [0, f, 360], [0, 0, 1.0]])
    c = np.asarray(position, float)
    fwd = np.asarray(target, float) - c
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = np.stack([right, down, fwd])
    t = -R @ c

    def project(x, y, z=0.0):
        p = K @ (R @ np.array([x, y, z]) + t)
        return p[:2] / p[2]

    H_court_to_img = K @ np.column_stack([R[:, 0], R[:, 1], t])
    return project, np.linalg.inv(H_court_to_img)


def _person_box(project, x, y, height_ft=6.0, width_ft=2.0):
    foot, head = project(x, y), project(x, y, height_ft)
    half = width_ft / 2 * (foot[1] - head[1]) / height_ft
    return [foot[0] - half, head[1], foot[0] + half, foot[1]]


def test_plausible_size_judges_boxes_in_feet():
    from courtvision.pipeline import pixels_per_foot, plausible_size

    project, H = _camera()
    near = _person_box(project, 42, 3)        # big in the image: close to the camera
    far = _person_box(project, 15, 46)        # small: far corner
    jump = _person_box(project, 60, 20, height_ft=8.5)
    giant = _person_box(project, 30, 10, height_ft=16, width_ft=10)  # curtain + table
    boxes = np.array([near, far, jump, giant])
    assert boxes[0, 3] - boxes[0, 1] > 2 * (boxes[1, 3] - boxes[1, 1])
    np.testing.assert_array_equal(plausible_size(boxes, 720, H), [True, True, True, False])

    feet = np.column_stack([(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]])
    est_ft = (boxes[:2, 3] - boxes[:2, 1]) / pixels_per_foot(feet[:2], H)
    np.testing.assert_allclose(est_ft, 6.0, rtol=0.2)   # scale is close to a person's

    lone = np.array([[0, 0, 100, 500]], float)          # no mapping: 70% of frame height
    assert not plausible_size(lone, 720)[0]
    assert plausible_size(np.array([near]), 720)[0]


def test_link_tracks_joins_broken_pieces():
    from courtvision.linking import link_tracks, relabel_frames
    from courtvision.possession import FrameRecord

    H = np.diag([0.1, 0.1, 1.0])               # 10 px per foot
    pieces = {                                  # id: (team, [(t, feet x ft, y ft)])
        1: (0, [(0.0, 10, 20), (0.5, 11, 20), (1.0, 12, 20)]),
        2: (0, [(2.0, 14, 20), (2.5, 15, 20)]),          # continues 1 after 1 s
        3: (0, [(2.0, 80, 20)]),                         # too far to be 1
        4: (1, [(1.5, 13, 21)]),                         # other team
        5: (0, [(0.0, 70, 30), (0.5, 70, 30), (1.0, 70, 30)]),
        6: (0, [(1.5, 71, 30), (2.0, 72, 30)]),          # continues 5
    }
    by_time: dict[float, list] = {}
    for tid, (_, obs) in pieces.items():
        for t, x, y in obs:
            by_time.setdefault(t, []).append((tid, [10 * x - 10, 10 * y - 60, 10 * x + 10, 10 * y]))
    frames = [FrameRecord(frame=i, t=t, player_xyxy=np.array([b for _, b in obs], float),
                          player_track_ids=np.array([i for i, _ in obs]), ball_xyxy=None,
                          hoop_xyxy=np.zeros((0, 4)), court_H=H)
              for i, (t, obs) in enumerate(sorted(by_time.items()))]

    chain = link_tracks(frames, {tid: team for tid, (team, _) in pieces.items()})
    assert chain == {1: 1, 2: 1, 3: 3, 4: 4, 5: 5, 6: 5}
    relabel_frames(frames, chain)
    assert sorted({int(i) for f in frames for i in f.player_track_ids}) == [1, 3, 4, 5]


def test_tracking_reports_stage_timing(tmp_path, config):
    clip = make_clip(tmp_path / "t.mp4")
    result = process_video(clip, config, detector=FakeDetector(), court_mapper=lambda f: H_FAKE)
    timing = result.tracking.stats["ms_per_frame"]
    assert set(timing) == {"decode", "detection", "court", "tracking"}
    assert set(result.tracking.stats["dropped"]) == {"cut_off", "too_big", "off_court"}
