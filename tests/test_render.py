"""Tests for tennis3d.render. Expected values are computed from camera geometry here."""

import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from tennis3d import render as R
from tennis3d.camera import Camera, sample_broadcast_camera
from tennis3d.court import HALF_LENGTH, net_height
from tennis3d.dataset import save_rally
from tennis3d.observe import observe
from tennis3d.physics import BALL_RADIUS
from tennis3d.rally import generate_rally

W, H = 640, 360
ROOT = Path(__file__).resolve().parents[1]
COURT = np.array(R.COURT_COLOR)
LINE = np.array(R.LINE_COLOR)
SURR = np.array(R.SURROUND_COLOR)
SKY = np.array(R.SKY_COLOR)
BALL = np.array(R.BALL_COLOR)


def cam_for(target, f=1200, offset=(0.0, -4.0, 5.0), w=W, h=H):
    target = np.asarray(target, dtype=float)
    return Camera.look_at(target + np.asarray(offset), target, f, w, h)


def zc(cam, p):
    return float((cam.R @ np.asarray(p, dtype=float) + cam.t)[2])


def px(cam, p):
    uv = cam.project(np.array([p], dtype=float))[0]
    assert np.all(np.isfinite(uv))
    assert 10 <= uv[0] <= cam.width - 10 and 10 <= uv[1] <= cam.height - 10
    return uv


def pix(cam, p):
    uv = px(cam, p)
    return int(round(uv[0])), int(round(uv[1]))


def width_px(cam, p, axis, width):
    a = np.array(p, dtype=float)
    b = a.copy()
    a[axis] -= width / 2
    b[axis] += width / 2
    return float(np.linalg.norm(cam.project(np.array([a]))[0] - cam.project(np.array([b]))[0]))


def bg_for(cam):
    return R.render_background(cam)


# ---------------------------------------------------------------- background

def test_background_dtypes_and_shapes():
    cam = cam_for((0, -3, 0))
    rgb, depth = bg_for(cam)
    assert rgb.shape == (H, W, 3) and rgb.dtype == np.uint8
    assert depth.shape == (H, W) and depth.dtype == np.float32


@pytest.mark.parametrize("p", [(2, -3, 0), (-2.5, 8.5, 0), (0, -13.5, 0), (6.5, -4, 0), (-1.5, 3, 0)])
def test_ground_depth_and_court_colour(p):
    cam = cam_for(p)
    rgb, depth = bg_for(cam)
    u, v = pix(cam, p)
    expected = zc(cam, p)
    assert abs(float(depth[v, u]) - expected) / expected < 0.01
    assert np.all(np.abs(rgb[v, u].astype(int) - COURT) <= 20)


def test_surround_colour_and_depth():
    for p in [(9, 0, 0), (0, -17, 0)]:
        cam = cam_for(p)
        rgb, depth = bg_for(cam)
        u, v = pix(cam, p)
        assert np.all(np.abs(rgb[v, u].astype(int) - SURR) <= 20)
        assert abs(float(depth[v, u]) - zc(cam, p)) / zc(cam, p) < 0.01


@pytest.mark.parametrize("p,axis,width", [
    ((0, -HALF_LENGTH, 0), 1, 0.10),       # baseline middle
    ((0, -6.4, 0), 1, 0.05),               # centre T (service line)
    ((0, -6.4, 0), 0, 0.05),               # centre T (centre service line)
    ((-5.485, -3, 0), 0, 0.05),            # doubles sideline
    ((4.115, -3, 0), 0, 0.05),             # singles sideline
    ((2, 6.4, 0), 1, 0.05),                # far service line
])
def test_line_centres_are_line_coloured(p, axis, width):
    cam = cam_for(p, offset=(0.0, -4.0, 5.0))
    assert width_px(cam, p, axis, width) >= 4
    rgb, depth = bg_for(cam)
    u, v = pix(cam, p)
    assert np.all(np.abs(rgb[v, u].astype(int) - LINE) <= 25)
    assert abs(float(depth[v, u]) - zc(cam, p)) / zc(cam, p) < 0.01


def test_line_has_court_colour_beside_it():
    # 0.5 m beside the baseline middle on each side is court (inside) / run-off (outside)
    for y in (-HALF_LENGTH + 0.5, -HALF_LENGTH - 0.5):
        p = (2, y, 0)
        cam = cam_for((2, -HALF_LENGTH, 0))
        rgb, _ = bg_for(cam)
        u, v = pix(cam, p)
        assert np.all(np.abs(rgb[v, u].astype(int) - COURT) <= 20)


def test_sky_has_no_depth():
    cam = Camera.look_at((0, -15, 3), (0, 0, 3), 600, W, H)
    rgb, depth = bg_for(cam)
    assert np.all(np.isinf(depth[:100]))
    assert np.all(np.abs(rgb[:100].astype(int) - SKY) <= 10)
    assert np.all(np.isfinite(depth[-1]))


def test_net_body_depth_and_colour():
    p = (2, 0, 0.5)
    cam = cam_for(p, offset=(0.0, -6.0, 4.0))
    rgb, depth = bg_for(cam)
    u, v = pix(cam, p)
    expected = zc(cam, p)
    assert abs(float(depth[v, u]) - expected) / expected < 0.01
    # the ground behind the net on this ray is farther
    origin, d = cam.ray(np.array([[u, v]], dtype=float))
    s = -origin[2] / d[0, 2]
    behind = origin + s * d[0]
    assert behind[1] > 0 and zc(cam, behind) > expected + 0.2
    assert rgb[v, u].astype(int).sum() < COURT.sum() - 60


def test_net_tape_is_white():
    x = 2.0
    p = (x, 0, net_height(x) - 0.025)
    cam = cam_for(p, offset=(0.0, -6.0, 4.0))
    assert width_px(cam, p, 2, 0.05) >= 4
    rgb, depth = bg_for(cam)
    u, v = pix(cam, p)
    assert np.all(rgb[v, u] >= 200)
    assert abs(float(depth[v, u]) - zc(cam, p)) / zc(cam, p) < 0.01


def test_background_noise_is_mild_and_seeded():
    cam = cam_for((2, -3, 0))
    plain, _ = R.render_background(cam)
    a, _ = R.render_background(cam, np.random.default_rng(1))
    b, _ = R.render_background(cam, np.random.default_rng(1))
    np.testing.assert_array_equal(a, b)
    u, v = pix(cam, (2, -3, 0))
    assert np.all(np.abs(a[v, u].astype(int) - COURT) <= 8 + 20)
    assert not np.array_equal(a, plain)


# ---------------------------------------------------------------------- ball

BALL_P = np.array([1.0, -3.0, 1.5])


def ball_cam(p=BALL_P):
    return cam_for(p, f=1500, offset=(0.0, -6.0, 4.0))


def ball_mask(rgb):
    return np.all(np.abs(rgb.astype(int) - BALL) <= 25, axis=2)


def test_ball_disc_colour_depth_and_size():
    cam = ball_cam()
    bg = bg_for(cam)
    Z = zc(cam, BALL_P)
    r_px = cam.K[0, 0] * BALL_RADIUS / Z
    assert r_px >= 3
    rgb, depth = R.render_frame(cam, bg, BALL_P, np.zeros(3), 50.0)
    assert rgb.shape == (H, W, 3) and rgb.dtype == np.uint8
    assert depth.shape == (H, W) and depth.dtype == np.float32
    u, v = pix(cam, BALL_P)
    assert np.all(np.abs(rgb[v, u].astype(int) - BALL) <= 25)
    assert abs(float(depth[v, u]) - (Z - BALL_RADIUS)) <= 0.01
    n = int(ball_mask(rgb).sum())
    expected = np.pi * r_px ** 2
    assert abs(n - expected) <= 0.35 * expected
    # background untouched outside the disc neighbourhood
    far = np.ones((H, W), bool)
    far[max(v - 40, 0):v + 40, max(u - 40, 0):u + 40] = False
    np.testing.assert_array_equal(rgb[far], bg[0][far])


def test_render_frame_does_not_modify_background():
    cam = ball_cam()
    bg = bg_for(cam)
    rgb0, d0 = bg[0].copy(), bg[1].copy()
    R.render_frame(cam, bg, BALL_P, np.array([5.0, 0, 0]), 50.0)
    np.testing.assert_array_equal(bg[0], rgb0)
    np.testing.assert_array_equal(bg[1], d0)


def test_motion_blur_streak_along_velocity():
    cam = ball_cam()
    bg = bg_for(cam)
    fps, shutter, speed = 50.0, 0.5, 30.0
    vel = np.array([speed, 0, 0])
    half = speed * shutter / (2 * fps)
    uv0 = px(cam, BALL_P - [half, 0, 0])
    uv1 = px(cam, BALL_P + [half, 0, 0])
    disp = np.linalg.norm(uv1 - uv0)
    assert disp > 30
    # image u axis is world x for this camera
    assert abs(uv1[1] - uv0[1]) < 2
    rgb, _ = R.render_frame(cam, bg, BALL_P, vel, fps, shutter=shutter)
    diff = np.abs(rgb.astype(int) - bg[0].astype(int)).max(axis=2) > 8
    rows = np.flatnonzero(diff.any(axis=1))
    cols = np.flatnonzero(diff.any(axis=0))
    ext_v = rows.max() - rows.min() + 1
    ext_u = cols.max() - cols.min() + 1
    r_px = cam.K[0, 0] * BALL_RADIUS / zc(cam, BALL_P)
    assert ext_u > 2 * ext_v
    assert 0.8 * disp <= ext_u <= 1.2 * (disp + 2 * r_px) + 4
    # still ball-like along the middle of the streak, zero blur gives a compact disc
    rgb0, _ = R.render_frame(cam, bg, BALL_P, np.zeros(3), fps, shutter=shutter)
    d0 = np.abs(rgb0.astype(int) - bg[0].astype(int)).max(axis=2) > 8
    assert (np.ptp(np.flatnonzero(d0.any(axis=0))) + 1) < 0.5 * ext_u


def _behind_net_ball(k):
    x = 2.0
    tape = np.array([x, 0, net_height(x) - 0.025])
    eye = tape + np.array([0.0, -6.0, 4.0])
    cam = Camera.look_at(eye, tape, 1500, W, H)
    ball = eye + k * (tape - eye)
    return cam, tape, ball


def test_ball_behind_net_hidden_by_tape():
    cam, tape, ball = _behind_net_ball(7.0 / 6.0)
    assert ball[1] > 0.5
    assert width_px(cam, tape, 2, 0.05) >= 4
    bg = bg_for(cam)
    rgb, depth = R.render_frame(cam, bg, ball, np.zeros(3), 50.0)
    u, v = pix(cam, tape)
    assert np.all(rgb[v, u] >= 200)
    assert ball_mask(rgb).sum() == 0
    assert abs(float(depth[v, u]) - zc(cam, tape)) / zc(cam, tape) < 0.01


def test_ball_in_front_of_net_is_visible_control():
    cam, tape, ball = _behind_net_ball(5.0 / 6.0)
    assert ball[1] < -0.5
    bg = bg_for(cam)
    rgb, depth = R.render_frame(cam, bg, ball, np.zeros(3), 50.0)
    u, v = pix(cam, ball)
    assert np.all(np.abs(rgb[v, u].astype(int) - BALL) <= 25)
    assert abs(float(depth[v, u]) - (zc(cam, ball) - BALL_RADIUS)) <= 0.01


@pytest.mark.parametrize("which", ["nan", "behind"])
def test_invalid_ball_gives_background(which):
    cam = ball_cam()
    bg = bg_for(cam)
    if which == "nan":
        ball = np.array([np.nan, np.nan, np.nan])
    else:
        forward = cam.R[2]
        ball = cam.center() - 3 * forward
        assert zc(cam, ball) < 0
    rgb, depth = R.render_frame(cam, bg, ball, np.zeros(3), 50.0)
    np.testing.assert_array_equal(rgb, bg[0])
    np.testing.assert_array_equal(depth, bg[1])


# ------------------------------------------------------------------- players

def test_player_box_colour_and_depth_test():
    near = np.array([0.0, -8.0, 0.0])
    far = np.array([0.0, 8.0, 0.0])
    centre = near + [0, 0, 0.9]
    cam = Camera.look_at(near + [0, -6, 5], centre, 1000, W, H)
    bg = bg_for(cam)
    rgb, depth = R.render_frame(cam, bg, np.full(3, np.nan), np.zeros(3), 50.0, players=(near, far))
    u, v = pix(cam, centre)
    assert np.all(np.abs(rgb[v, u].astype(int) - np.array([200, 60, 60])) <= 12)
    # the box is nearer than the ground it stands on
    assert depth[v, u] < zc(cam, centre) + 0.2
    assert depth[v, u] < bg[1][v, u]


# ----------------------------------------------------------- player_positions

def _rally(seed=3, **kw):
    return generate_rally(np.random.default_rng(seed), **kw)


def _hits(r):
    return [e for e in r.events if e.kind == "hit"]


def test_player_positions_shapes_and_hit_frames():
    r = _rally(3, n_shots=(3, 4))
    near, far = R.player_positions(r)
    n = len(r.t)
    assert near.shape == (n, 3) and far.shape == (n, 3)
    assert np.all(near[:, 2] == 0) and np.all(far[:, 2] == 0)
    hits = _hits(r)
    for who, arr in (("near", near), ("far", far)):
        own = [e for e in hits if (e.xyz[1] < 0) == (who == "near")]
        assert own
        # speed bound: one frame of movement
        times = [e.time for e in own]
        pts = [e.xyz[:2] for e in own]
        speeds = [np.linalg.norm(pts[i + 1] - pts[i]) / (times[i + 1] - times[i]) for i in range(len(own) - 1)]
        tol = (max(speeds) if speeds else 0.0) / r.fps + 1e-6
        for e in own:
            assert np.linalg.norm(arr[e.frame, :2] - e.xyz[:2]) <= tol
        # holds still before first and after last
        first, last = own[0], own[-1]
        for k in range(len(r.t)):
            if r.t[k] <= first.time:
                np.testing.assert_allclose(arr[k, :2], first.xyz[:2], atol=1e-6)
            if r.t[k] >= last.time:
                np.testing.assert_allclose(arr[k, :2], last.xyz[:2], atol=1e-6)
        # linear in between
        for a, b in zip(own[:-1], own[1:]):
            for k in range(len(r.t)):
                if a.time < r.t[k] < b.time:
                    f = (r.t[k] - a.time) / (b.time - a.time)
                    np.testing.assert_allclose(
                        arr[k, :2], a.xyz[:2] + f * (b.xyz[:2] - a.xyz[:2]), atol=1e-6,
                    )
    assert np.all(near[[e.frame for e in hits if e.xyz[1] < 0], 1] < 0)
    assert np.all(far[[e.frame for e in hits if e.xyz[1] > 0], 1] > 0)


def test_first_hit_exact_at_time_zero():
    r = _rally(8, n_shots=(2, 3))
    near, _ = R.player_positions(r)
    first = _hits(r)[0]
    assert first.time == 0.0 and first.frame == 0
    np.testing.assert_allclose(near[0, :2], first.xyz[:2], atol=1e-6)


def test_player_that_never_hits_stands_at_default():
    r = _rally(4, n_shots=(1, 1))
    assert len(_hits(r)) == 1
    near, far = R.player_positions(r)
    np.testing.assert_allclose(far[:, 0], 0.0, atol=1e-9)
    np.testing.assert_allclose(far[:, 1], HALF_LENGTH + 1, atol=1e-9)
    assert np.all(far[:, 2] == 0)
    assert np.all(near[:, 1] < 0)


# --------------------------------------------------------------- render_rally

def _small_setup(seed=11):
    rng = np.random.default_rng(seed)
    r = generate_rally(rng, fps=25.0, n_shots=(2, 2))
    cam = sample_broadcast_camera(rng, 320, 180)
    return rng, r, cam


def test_render_rally_writes_video_and_depth(tmp_path):
    _, r, cam = _small_setup()
    out = tmp_path / "o"
    res = R.render_rally(r, cam, out, rng=np.random.default_rng(0))
    n = len(r.t)
    assert {"video", "depth", "frames"} <= set(res)
    assert res["frames"] == n
    assert Path(res["video"]).exists() and Path(res["depth"]).exists()
    assert Path(res["video"]).name == "video.mp4" and Path(res["depth"]).name == "depth.npz"
    cap = cv2.VideoCapture(str(res["video"]))
    assert cap.isOpened()
    count = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        assert frame.shape == (180, 320, 3)
        count += 1
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    assert count == n
    assert abs(fps - r.fps) < 0.5
    with np.load(res["depth"]) as z:
        d = z["depth"]
    assert d.shape == (n, 180, 320) and d.dtype == np.float16


def test_render_rally_without_players(tmp_path):
    _, r, cam = _small_setup(12)
    res = R.render_rally(r, cam, tmp_path / "np", players=False)
    assert res["frames"] == len(r.t)


def test_cli_renders_saved_rally(tmp_path):
    rng, r, cam = _small_setup(13)
    obs = observe(r, cam, rng)
    f = tmp_path / "f.npz"
    save_rally(f, r, cam, obs)
    out = tmp_path / "d"
    proc = subprocess.run(
        [sys.executable, "-m", "tennis3d.render", "--rally", str(f), "--out", str(out)],
        cwd=ROOT, capture_output=True, text=True, timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    assert (out / "video.mp4").exists()
    with np.load(out / "depth.npz") as z:
        assert z["depth"].shape == (len(r.t), 180, 320)
    cap = cv2.VideoCapture(str(out / "video.mp4"))
    assert cap.isOpened()
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == len(r.t)
    cap.release()
