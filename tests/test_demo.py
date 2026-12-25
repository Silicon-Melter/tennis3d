"""Demo video maker: tennis3d/demo.py and scripts/demo_video.py, checked against hand geometry and simulator truth."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tennis3d.camera import Camera
from tennis3d.court import COURT_KEYPOINTS_3D, NET_TOP_POINTS_3D
from tennis3d.rally import generate_rally
from tennis3d.render import player_positions, render_background, render_frame

ROOT = Path(__file__).resolve().parents[1]
W, H, FPS = 640, 360, 25.0
GREEN, RED = (60, 220, 90), (240, 70, 70)


def _net(x):
    return 0.914 + (1.07 - 0.914) * min(abs(x), 6.4) / 6.4


# ---------------------------------------------------------------- shot_stats

def test_shot_speed_and_clearance_constant_velocity():
    from tennis3d.demo import shot_stats

    t = np.arange(50) / 50.0
    v = np.array([18.0, 24.0, 0.0])  # |v| = 30 m/s
    xyz = np.array([-9.0, -10.0, 1.5]) + t[:, None] * v
    stats = shot_stats(xyz, 50.0, np.array([0.0]))
    assert len(stats) == 1
    s = stats[0]
    assert s["t_hit"] == pytest.approx(0.0)
    assert s["speed_kmh"] == pytest.approx(108.0, rel=0.01)
    x_cross = -9.0 + 18.0 * (10.0 / 24.0)
    assert s["net_clearance_m"] == pytest.approx(1.5 - _net(x_cross), abs=0.01)
    assert s["bounce_xyz"] is None


def test_net_clearance_centre():
    from tennis3d.demo import shot_stats

    y = np.linspace(-5.03, 4.97, 50)  # no frame exactly on y = 0
    xyz = np.column_stack((np.zeros(50), y, np.full(50, 1.5)))
    s = shot_stats(xyz, 50.0, np.array([0.0]))[0]
    assert s["net_clearance_m"] == pytest.approx(1.5 - 0.914, abs=0.01)


def test_no_net_crossing_is_none():
    from tennis3d.demo import shot_stats

    xyz = np.column_stack((np.zeros(30), np.linspace(2, 9, 30), np.full(30, 1.5)))
    assert shot_stats(xyz, 50.0, np.array([0.0]))[0]["net_clearance_m"] is None


def _bounce_segment(x, y_dir):
    i = np.arange(40)
    y = y_dir * (-2.0 + 0.4 * i)
    z = 0.05 + 0.02 * (i - 25.0) ** 2
    return np.column_stack((np.full(40, x), y, z))


def test_bounce_call_and_margin_with_nans_and_two_hits():
    from tennis3d.demo import shot_stats

    xyz = np.vstack((_bounce_segment(4.0, 1.0), _bounce_segment(4.3, -1.0)))
    xyz[12] = np.nan
    xyz[60] = np.nan
    stats = shot_stats(xyz, 50.0, np.array([0.0, 0.8]))
    assert len(stats) == 2
    a, b = stats
    assert a["t_hit"] == pytest.approx(0.0) and b["t_hit"] == pytest.approx(0.8)

    assert a["receiving_side"] == 1
    assert a["is_in"] is True
    assert a["margin_m"] == pytest.approx(0.115, abs=0.01)
    assert a["bounce_xyz"][0] == pytest.approx(4.0, abs=0.02)
    assert a["bounce_xyz"][2] < 0.1
    assert a["net_clearance_m"] == pytest.approx(xyz[5, 2] - _net(4.0), abs=0.01)

    assert b["receiving_side"] == -1
    assert b["is_in"] is False
    assert b["margin_m"] == pytest.approx(-0.185, abs=0.01)
    assert b["bounce_xyz"][1] < 0


def test_shot_stats_all_nan_does_not_raise():
    from tennis3d.demo import shot_stats

    stats = shot_stats(np.full((20, 3), np.nan), 50.0, np.array([0.0]))
    assert len(stats) == 1


# ---------------------------------------------------------------- drawing

@pytest.fixture(scope="module")
def view():
    return Camera.look_at([0, -20, 8], [0, 0, 0.5], 800, 640, 480)


def _blank():
    return np.zeros((480, 640, 3), np.uint8)


def _changed_near(img, uv, r=2):
    u, v = int(round(uv[0])), int(round(uv[1]))
    return img[v - r:v + r + 1, u - r:u + r + 1].sum() > 0


def test_draw_ball(view):
    from tennis3d.demo import draw_ball

    img = _blank()
    p = np.array([0.0, 0.0, 1.0])
    uv = view.project(p[None])[0]
    draw_ball(img, view, p)
    assert _changed_near(img, uv, 0)
    assert not _changed_near(img, uv + [50, 0], 0)
    assert not _changed_near(img, uv - [50, 0], 0)


def test_draw_path(view):
    from tennis3d.demo import draw_path

    img = _blank()
    pts = np.array([[0.0, 0.0, 1.0], [0.1, 0.0, 1.0], [0.2, 0.0, 1.0]])
    uv = view.project(pts)
    draw_path(img, view, pts, (255, 255, 255), thickness=2)
    assert _changed_near(img, uv[0], 1) and _changed_near(img, uv[2], 1)
    assert not _changed_near(img, uv[1] + [50, 0], 0)


def test_draw_path_ignores_nan_and_behind_camera(view):
    from tennis3d.demo import draw_path

    img = _blank()
    pts = np.array([[0.0, 0.0, 1.0], [np.nan] * 3, [0.2, 0.0, 1.0], [0.0, -40.0, 1.0]])
    draw_path(img, view, pts, (255, 255, 255))
    assert img.sum() > 0


def test_draw_bounces_colours(view):
    from tennis3d.demo import draw_bounces

    def count(img, colour):
        return int((np.abs(img.astype(int) - colour).max(axis=2) < 40).sum())

    p = np.array([0.0, 0.0, 0.0])
    uv = view.project(p[None])[0]
    for is_in, want, other in ((True, GREEN, RED), (False, RED, GREEN)):
        img = _blank()
        draw_bounces(img, view, [(p, is_in)])
        assert count(img, want) > 5
        assert count(img, other) == 0
        assert not _changed_near(img, uv + [50, 0], 0)


# ---------------------------------------------------------------- view_camera

def test_view_camera_deterministic_and_centred():
    from tennis3d.demo import view_camera

    a, b = view_camera(3.3, 768, 648), view_camera(3.3, 768, 648)
    np.testing.assert_array_equal(a.K, b.K)
    np.testing.assert_array_equal(a.R, b.R)
    np.testing.assert_array_equal(a.t, b.t)
    for w, h in ((768, 648), (1920, 1080)):
        for t in np.arange(0, 30.01, 1.0):
            cam = view_camera(float(t), w, h)
            u, v = cam.project(np.zeros((1, 3)))[0]
            assert 0 <= u < w and 0 <= v < h, (t, u, v)
    c0 = view_camera(0.0, 768, 648).center()
    assert c0[2] == pytest.approx(12.0, abs=0.1)
    assert np.hypot(c0[0], c0[1]) == pytest.approx(30.0, abs=0.5)
    assert c0[1] < -20 and abs(c0[0]) < 1.0


# ---------------------------------------------------------------- rendered clip

@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    import cv2

    root = tmp_path_factory.mktemp("demo")
    cam = Camera.look_at([0.7, -26, 9], [0, -1, 0], 400, W, H)
    rally = generate_rally(np.random.default_rng(3), fps=FPS, n_shots=(2, 2))
    n = min(len(rally.t), 60)
    background = render_background(cam)
    feet = player_positions(rally)
    frames = []
    video = root / "clip.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    assert writer.isOpened()
    for i in range(n):
        rgb, _ = render_frame(
            cam, background, rally.xyz[i], rally.vel[i], FPS, (feet[0][i], feet[1][i]),
        )
        frames.append(np.ascontiguousarray(rgb))
        writer.write(np.ascontiguousarray(rgb[..., ::-1]))
    writer.release()

    hits = [e.time for e in rally.events if e.kind == "hit" and e.frame < n]
    bounces = [e for e in rally.events if e.kind == "bounce" and e.frame < n]
    shots = []
    for k, t in enumerate(hits):
        end = hits[k + 1] if k + 1 < len(hits) else n / FPS
        mine = [e for e in bounces if t <= e.time < end]
        shots.append({"t_hit": t, "rms_px": 0.5, "n_obs": 10,
                      "bounce_xyz": mine[0].xyz.tolist() if mine else None})
    method = {
        "seconds": 1.5,
        "xyz": [[float(c) for c in p] for p in rally.xyz[:n]],
        "shots": shots,
        "bounces": [{"xyz": e.xyz.tolist(), "is_in": bool(e.is_in), "line_margin_m": 0.1}
                    for e in bounces],
    }
    results = {
        "fps": FPS, "img_size": [W, H],
        "court_kp_uv": cam.project(COURT_KEYPOINTS_3D).tolist(),
        "net_kp_uv": cam.project(NET_TOP_POINTS_3D).tolist(),
        "hit_times": hits,
        "B": dict(method), "C": {"seconds": 0.5, "xyz": method["xyz"]}, "H": method,
    }
    rpath = root / "results.json"
    rpath.write_text(json.dumps(results))
    return dict(root=root, video=video, results=results, rpath=rpath, frames=frames,
                rally=rally, cam=cam, n=n)


def test_compose_frame(clip):
    import cv2
    from tennis3d.demo import compose_frame, make_context

    ctx = make_context(clip["results"], method="H", size=(1920, 1080), trail_s=0.6)
    rally, cam = clip["rally"], clip["cam"]
    scale = 1152 / W
    candidates = []
    for i in range(3, clip["n"]):
        p = rally.xyz[i]
        uv = cam.project(p[None])[0]
        if p[2] > 1.0 and 40 < uv[0] < W - 40 and 40 < uv[1] < H - 40:
            candidates.append(i)
    assert candidates
    i = candidates[len(candidates) // 2]
    src = clip["frames"][i]
    out = compose_frame(src, i, ctx)
    assert out.shape == (1080, 1920, 3) and out.dtype == np.uint8

    ref = cv2.resize(src, (1152, 648), interpolation=cv2.INTER_AREA)
    diff = np.abs(out[:100, :100].astype(int) - ref[:100, :100].astype(int)).mean()
    assert diff < 4, diff

    target = cam.project(rally.xyz[i][None])[0] * scale
    cx, cy = int(round(target[0])), int(round(target[1]))
    win = out[cy - 20:cy + 21, cx - 20:cx + 21].astype(int)
    mask = np.abs(win - (255, 235, 60)).max(axis=2) < 30
    assert mask.sum() >= 10
    ys, xs = np.nonzero(mask)
    got = np.array([xs.mean() - 20 + cx, ys.mean() - 20 + cy])
    assert np.abs(got - target).max() <= 3, (got, target)


def _read_all(path):
    import cv2

    cap = cv2.VideoCapture(str(path))
    assert cap.isOpened()
    count, shape = 0, None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        count += 1
        shape = frame.shape
    cap.release()
    return count, shape


def _run(clip, out, *extra):
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "demo_video.py"),
         "--video", str(clip["video"]), "--results", str(clip["rpath"]),
         "--out", str(out), *extra],
        cwd=ROOT, capture_output=True, text=True, timeout=300,
    )


def test_demo_video_frame_count_and_size(clip):
    out = clip["root"] / "plain.mp4"
    proc = _run(clip, out, "--size", "960x540")
    assert proc.returncode == 0, proc.stderr[-3000:]
    count, shape = _read_all(out)
    assert count == clip["n"]
    assert shape[:2] == (540, 960)


def test_demo_video_slowmo_frame_count(clip):
    t0, t1, k = 0.81, 1.21, 3
    inside = sum(t0 <= i / FPS < t1 for i in range(clip["n"]))
    assert inside > 0
    out = clip["root"] / "slow.mp4"
    proc = _run(clip, out, "--size", "960x540", "--slowmo", str(t0) + ":" + str(t1) + ":" + str(k))
    assert proc.returncode == 0, proc.stderr[-3000:]
    count, shape = _read_all(out)
    assert count == clip["n"] + (k - 1) * inside
    assert shape[:2] == (540, 960)


@pytest.mark.parametrize("bad", ["abc", "1:2", "x:y:z"])
def test_demo_video_bad_slowmo_exits_2(clip, bad):
    proc = _run(clip, clip["root"] / "bad.mp4", "--slowmo", bad)
    assert proc.returncode == 2, (proc.returncode, proc.stderr[-1000:])
