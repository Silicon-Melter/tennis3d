"""Tests for tennis3d.video_front on our own rendered images, where the truth is known."""

import numpy as np
import pytest  # noqa: F401
from scipy.io import wavfile

from tennis3d.camera import Camera
from tennis3d.court import COURT_KEYPOINTS_3D, NET_TOP_POINTS_3D
from tennis3d.rally import generate_rally
from tennis3d.render import BALL_COLOR, player_positions, render_background, render_frame

from tennis3d import video_front  # noqa: E402  (missing on the current code, so these fail)

W, H, FPS = 640, 360, 25.0


@pytest.fixture(scope="module")
def cam():
    return Camera.look_at([0.7, -26, 9], [0, -1, 0], 400, W, H)


@pytest.fixture(scope="module")
def background(cam):
    return render_background(cam)


def test_refine_keypoints_from_rough_marks(cam, background):
    truth = cam.project(COURT_KEYPOINTS_3D)
    assert np.isfinite(truth).all()
    assert (truth >= 0).all() and (truth[:, 0] < W).all() and (truth[:, 1] < H).all()
    rng = np.random.default_rng(7)
    rough = truth + rng.uniform(-15, 15, truth.shape)
    net_truth = cam.project(NET_TOP_POINTS_3D)

    court_kp, net_kp, info = video_front.refine_keypoints(background[0], rough, None)
    court_kp = np.asarray(court_kp)
    assert court_kp.shape == (14, 2)
    assert net_kp is None
    err = np.linalg.norm(court_kp - truth, axis=1)
    assert np.median(err) < 2, err
    assert err.max() < 4, err
    assert info["line_rms_px"] < 2

    # Net points are optional; when given they come back as a (3, 2) array.
    rough_net = net_truth + rng.uniform(-8, 8, net_truth.shape)
    _, net_kp, _ = video_front.refine_keypoints(background[0], rough, rough_net)
    assert np.asarray(net_kp).shape == (3, 2)
    assert np.isfinite(net_kp).all()


def _flight_frames(cam, background, seed=11, n=60):
    rally = generate_rally(np.random.default_rng(seed), fps=FPS, n_shots=(2, 2))
    n = min(n, len(rally.t))
    feet = player_positions(rally)
    frames, truth, visible = [], cam.project(rally.xyz[:n]), np.zeros(n, bool)
    for i in range(n):
        rgb, depth = render_frame(
            cam, background, rally.xyz[i], rally.vel[i], FPS, (feet[0][i], feet[1][i]),
        )
        frames.append(rgb)
        u, v = truth[i]
        x, y = int(round(u)), int(round(v))
        if 3 <= x < W - 3 and 3 <= y < H - 3:
            z = rally.xyz[i] @ cam.R[2] + cam.t[2]
            # Visible when nothing closer than the ball is drawn at its pixel.
            visible[i] = depth[y, x] > z - 0.3
    return frames, truth, visible


def test_detect_ball_on_rendered_flight(cam, background):
    frames, truth, visible = _flight_frames(cam, background)
    assert visible.sum() >= 20
    uv, conf = video_front.detect_ball(frames, ball_rgb=BALL_COLOR, background=background[0])
    uv, conf = np.asarray(uv, float), np.asarray(conf, float)
    assert uv.shape == (len(frames), 2) and conf.shape == (len(frames),)
    found = np.isfinite(uv).all(axis=1)
    assert (conf[found] > 0).all() and (conf[found] <= 1).all()
    assert (conf[~found] == 0).all()

    err = np.linalg.norm(uv - truth, axis=1)
    assert found[visible].mean() >= 0.8
    assert np.median(err[visible & found]) < 2
    wrong = found & (err > 10)
    assert wrong.mean() < 0.05


def test_detect_ball_estimates_background_itself(cam, background):
    frames, truth, visible = _flight_frames(cam, background)
    uv, _ = video_front.detect_ball(frames)
    uv = np.asarray(uv, float)
    found = np.isfinite(uv).all(axis=1)
    assert found[visible].mean() >= 0.7
    assert np.median(np.linalg.norm(uv - truth, axis=1)[visible & found]) < 2


def test_detect_ball_without_ball(cam, background):
    # Players move around but there is no ball: almost nothing should be reported.
    rally = generate_rally(np.random.default_rng(11), fps=FPS, n_shots=(2, 2))
    feet = player_positions(rally)
    n = min(40, len(rally.t))
    nowhere = np.full(3, np.nan)
    frames = [
        render_frame(cam, background, nowhere, np.zeros(3), FPS, (feet[0][i], feet[1][i]))[0]
        for i in range(n)
    ]
    uv, conf = video_front.detect_ball(frames, background=background[0])
    uv, conf = np.asarray(uv, float), np.asarray(conf, float)
    empty = np.isnan(uv).all(axis=1) & (conf == 0)
    assert empty.mean() >= 0.95


def _click(rng, sr, n=0.003):
    m = int(sr * n)
    return rng.normal(0, 1, m) * np.exp(-np.arange(m) / (sr * 0.0008))


def _write_audio(path, clicks, sr=48000, seconds=4.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(sr * seconds)) / sr
    x = 0.005 * rng.normal(size=t.size) + 0.02 * np.sin(2 * np.pi * 50 * t)
    for c in clicks:
        i = int(round(c * sr))
        burst = 0.6 * _click(rng, sr)
        x[i:i + burst.size] += burst
    wavfile.write(str(path), sr, (np.clip(x, -1, 1) * 32767).astype(np.int16))


def test_audio_hits_finds_clicks(tmp_path):
    clicks = np.array([0.5, 1.1, 1.9, 2.6, 3.4])
    path = tmp_path / "a.wav"
    _write_audio(path, clicks)
    hits = np.asarray(video_front.audio_hits(path), float)
    assert len(hits) == len(clicks), hits
    assert (np.diff(hits) > 0).all()
    assert np.abs(hits - clicks).max() < 0.010


def test_audio_hits_min_gap(tmp_path):
    path = tmp_path / "b.wav"
    _write_audio(path, [1.0, 1.2, 3.0], seed=1)
    hits = np.asarray(video_front.audio_hits(path, min_gap_s=0.35), float)
    assert len(hits) == 2, hits
    assert min(abs(hits[0] - 1.0), abs(hits[0] - 1.2)) < 0.010 and abs(hits[1] - 3.0) < 0.010
