"""Geometry tests for tennis3d.depth_baseline, with expected values computed independently here."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tennis3d.camera import Camera
from tennis3d.court import DOUBLES_HALF_WIDTH, HALF_LENGTH

ROOT = Path(__file__).resolve().parents[1]
BALL_R = 0.0335


def _db():
    from tennis3d import depth_baseline
    return depth_baseline


def make_cam():
    return Camera.look_at([0.7, -26.0, 9.0], [0.0, -1.0, 0.0], 400.0, 640, 360)


# ---- own geometry (no calls into the code under test) -------------------------------------

def own_project(cam, X):
    X = np.atleast_2d(np.asarray(X, float))
    p = X @ cam.R.T + cam.t
    f, cx, cy = cam.K[0, 0], cam.K[0, 2], cam.K[1, 2]
    return np.stack([f * p[:, 0] / p[:, 2] + cx, f * p[:, 1] / p[:, 2] + cy], axis=1), p[:, 2]


def own_ground_z(cam, u, v):
    """Camera-frame Z of the ray through pixel (u, v) meeting z = 0; inf if it misses."""
    f, cx, cy = cam.K[0, 0], cam.K[0, 2], cam.K[1, 2]
    d_cam = np.array([(u - cx) / f, (v - cy) / f, 1.0])
    d_world = cam.R.T @ d_cam
    c = -cam.R.T @ cam.t
    if d_world[2] >= 0:
        return np.inf
    s = -c[2] / d_world[2]
    return s if s > 0 else np.inf  # d_cam[2] == 1, so s is the camera-frame Z


def own_ground_map(cam):
    out = np.empty((cam.height, cam.width))
    for i in range(cam.height):
        for j in range(cam.width):
            out[i, j] = own_ground_z(cam, j, i)
    return out


def pixel_inside(cam, uv, margin=15):
    return (margin <= uv[0] <= cam.width - 1 - margin) and (margin <= uv[1] <= cam.height - 1 - margin)


# ---- backproject --------------------------------------------------------------------------

def test_backproject_roundtrip_and_nan():
    db = _db()
    cam = make_cam()
    rng = np.random.default_rng(1)
    X = np.column_stack([rng.uniform(-5, 5, 40), rng.uniform(-10, 10, 40), rng.uniform(0, 4, 40)])
    uv, z = own_project(cam, X)
    assert (z > 0).all()
    out = db.backproject(cam, uv, z)
    assert out.shape == (40, 3)
    np.testing.assert_allclose(out, X, atol=1e-9, rtol=0)

    uv2 = uv.copy()
    uv2[[3, 10]] = np.nan
    out2 = db.backproject(cam, uv2, z)
    assert np.isnan(out2[[3, 10]]).all()
    keep = np.setdiff1d(np.arange(40), [3, 10])
    np.testing.assert_allclose(out2[keep], X[keep], atol=1e-9, rtol=0)


# ---- court_plane_depth --------------------------------------------------------------------

def test_court_plane_depth_matches_own_intersection():
    db = _db()
    cam = make_cam()
    d = db.court_plane_depth(cam)
    assert d.shape == (360, 640)
    for u, v in [(317, 211), (346, 148), (320, 180), (474, 213), (309, 319), (180, 268), (10, 350), (600, 100)]:
        expected = own_ground_z(cam, u, v)
        assert np.isfinite(expected)
        assert d[v, u] == pytest.approx(expected, rel=1e-6)
    for u, v in [(320, 0), (100, 10), (500, 20), (0, 0), (639, 5)]:
        assert own_ground_z(cam, u, v) == np.inf
        assert d[v, u] == np.inf


# ---- court_mask ---------------------------------------------------------------------------

def test_court_mask():
    db = _db()
    cam = make_cam()
    m = db.court_mask(cam)
    assert m.shape == (360, 640) and m.dtype == bool

    def at(p):
        uv, z = own_project(cam, [p])
        assert z[0] > 0 and pixel_inside(cam, uv[0]), f"test camera does not see {p} with margin: {uv}"
        return m[int(round(uv[0, 1])), int(round(uv[0, 0]))]

    assert at((0, -6, 0))
    assert at((2, 7, 0))
    assert not at((0, -1, 0))            # 1 m from the net line
    assert not at((0, 1, 0))
    assert not at((DOUBLES_HALF_WIDTH + 3, -6, 0))   # surround
    assert not at((0, -HALF_LENGTH - 3, 0))          # behind the baseline
    assert not at((DOUBLES_HALF_WIDTH, HALF_LENGTH, 0))   # corner, inside the 0.5 m margin
    assert not at((-DOUBLES_HALF_WIDTH, -HALF_LENGTH, 0))
    assert not m[0:30, :].any()          # sky (above the horizon)
    assert m.any()


# ---- align_scale_shift --------------------------------------------------------------------

def _align_problem(seed=3):
    rng = np.random.default_rng(seed)
    h, w = 48, 64
    target = 10 + 5 * rng.random((h, w))
    s, b = 1.7, -0.9
    pred = (target - b) / s
    mask = np.zeros((h, w), bool)
    mask[8:40, 6:58] = True
    return pred, target, mask, s, b, rng


def test_align_exact():
    db = _db()
    pred, target, mask, s, b, _ = _align_problem()
    pred = pred.copy()
    pred[~mask] = np.nan  # outside the mask must not matter
    s_hat, b_hat = db.align_scale_shift(pred, target, mask)
    assert s_hat == pytest.approx(s, abs=1e-6)
    assert b_hat == pytest.approx(b, abs=1e-6)


def test_align_ignores_nonfinite_inside_mask():
    db = _db()
    pred, target, mask, s, b, _ = _align_problem()
    pred = pred.copy()
    target = target.copy()
    pred[10, 10] = np.nan
    target[12, 12] = np.inf
    s_hat, b_hat = db.align_scale_shift(pred, target, mask)
    assert s_hat == pytest.approx(s, abs=1e-6)
    assert b_hat == pytest.approx(b, abs=1e-6)


def test_align_robust_to_outliers():
    db = _db()
    pred, target, mask, s, b, rng = _align_problem()
    pred = pred.copy()
    idx = np.flatnonzero(mask.ravel())
    bad = rng.choice(idx, size=len(idx) // 10, replace=False)
    pred.ravel()[bad] = rng.uniform(-50, 200, size=len(bad))
    s_hat, b_hat = db.align_scale_shift(pred, target, mask)
    assert s_hat == pytest.approx(s, rel=0.02)
    assert b_hat == pytest.approx(b, abs=0.02 * abs(b))


# ---- ball_depth ---------------------------------------------------------------------------

def _disc_map(radius, centre=(60, 50), h=100, w=120):
    yy, xx = np.mgrid[0:h, 0:w]
    d = np.full((h, w), 30.0)
    d[(xx - centre[0]) ** 2 + (yy - centre[1]) ** 2 <= radius ** 2] = 10.0
    return d


def test_ball_depth_modes():
    db = _db()
    d = _disc_map(2.5)
    uv = np.array([60.0, 50.0])
    assert db.ball_depth(d, uv, 2, mode="near") == pytest.approx(10.0, abs=1e-6)
    med = db.ball_depth(d, uv, 2, mode="median")
    assert 10.0 <= med <= 30.0
    # window of radius 3 px holds 21+ disc pixels out of at most 29, so the median is the disc
    assert med == pytest.approx(10.0, abs=1e-6)
    # default mode is the median
    assert db.ball_depth(d, uv, 2) == pytest.approx(med)
    # a smaller disc: median is the background, near still finds the ball (5 of 29 pixels > 10 %)
    small = _disc_map(1.0)
    assert db.ball_depth(small, uv, 2, mode="near") == pytest.approx(10.0, abs=1e-6)
    assert db.ball_depth(small, uv, 2, mode="median") == pytest.approx(30.0, abs=1e-6)


def test_ball_depth_nan_and_outside():
    db = _db()
    d = _disc_map(2.5)
    for mode in ("median", "near"):
        assert np.isnan(db.ball_depth(d, np.array([np.nan, 5.0]), 2, mode=mode))
        assert np.isnan(db.ball_depth(d, np.array([5.0, np.nan]), 2, mode=mode))
        assert np.isnan(db.ball_depth(d, np.array([-100.0, -100.0]), 2, mode=mode))


def test_ball_depth_window_clipped_at_border():
    db = _db()
    h, w = 40, 50
    yy, xx = np.mgrid[0:h, 0:w]
    d = (xx + 100.0 * yy)
    radius_px = 2.1  # window radius 3.15 px: no lattice point sits on the boundary
    for uv in [(0.0, 0.0), (w - 1.0, h - 1.0), (0.3, 20.2), (25.0, h - 1.4)]:
        sel = (xx - uv[0]) ** 2 + (yy - uv[1]) ** 2 <= (1.5 * radius_px) ** 2
        vals = d[sel]
        assert vals.size > 0
        assert db.ball_depth(d, np.array(uv), radius_px, mode="median") == pytest.approx(np.median(vals))
        assert db.ball_depth(d, np.array(uv), radius_px, mode="near") == pytest.approx(
            np.percentile(vals, 10), abs=0.35 * (np.ptp(vals) / max(vals.size - 1, 1)) + 1e-9)


def test_ball_depth_min_window_radius_is_1p5():
    db = _db()
    h, w = 20, 20
    yy, xx = np.mgrid[0:h, 0:w]
    d = (xx + 100.0 * yy).astype(float)
    # radius_px tiny: window radius is 1.5, so the 9 pixels around (10, 10)
    got = db.ball_depth(d, np.array([10.0, 10.0]), 0.1, mode="median")
    sel = (xx - 10) ** 2 + (yy - 10) ** 2 <= 1.5 ** 2
    assert sel.sum() == 9
    assert got == pytest.approx(np.median(d[sel]))


# ---- ball_radius_px -----------------------------------------------------------------------

def test_ball_radius_px():
    db = _db()
    cam = make_cam()
    X = np.array([[1.0, -3.0, 1.5], [-2.0, 5.0, 2.5], [0.5, -8.0, 0.8]])
    _, z = own_project(cam, X)
    r = db.ball_radius_px(cam, X)
    assert r.shape == (3,)
    np.testing.assert_allclose(r, cam.K[0, 0] * BALL_R / z, rtol=1e-9)


# ---- method_a -----------------------------------------------------------------------------

BALLS = np.array([[1.0, -3.0, 1.5], [-2.0, 5.0, 2.5], [0.5, -8.0, 0.8]])


def _ball_pixels(cam):
    uv, z = own_project(cam, BALLS)
    for p, q in zip(BALLS, uv):
        assert pixel_inside(cam, q, 10), f"test camera does not see {p} with margin: {q}"
    return uv, z


def test_method_a_no_align():
    db = _db()
    cam = make_cam()
    uv, z = _ball_pixels(cam)
    uv = np.vstack([uv, [np.nan, np.nan]])
    z = np.append(z, 20.0)
    radius = np.full(len(uv), 2.0)
    maps = [np.full((360, 640), zi) for zi in z]
    expected = np.vstack([BALLS, [np.nan] * 3])
    for mode in ("median", "near"):
        out = db.method_a(lambda i: maps[i], uv, cam, radius, mode=mode, align=False)
        assert out.shape == (4, 3)
        np.testing.assert_allclose(out[:3], BALLS, atol=1e-6, rtol=0)
        assert np.isnan(out[3]).all()
    # an iterable of maps works too
    out = db.method_a(iter(maps), uv, cam, radius, align=False)
    np.testing.assert_allclose(out[:3], BALLS, atol=1e-6, rtol=0)
    assert np.isnan(out[3]).all()


def test_method_a_align():
    db = _db()
    cam = make_cam()
    uv, z = _ball_pixels(cam)
    radius = np.full(len(uv), 2.0)
    plane = own_ground_map(cam)
    base = 1.25 * plane + 0.4
    maps = []
    for q, zi in zip(uv, z):
        m = base.copy()
        u, v = int(round(q[0])), int(round(q[1]))
        m[v - 6:v + 7, u - 6:u + 7] = 1.25 * zi + 0.4   # the network's reading at the ball
        maps.append(m)
    out = db.method_a(lambda i: maps[i], uv, cam, radius, mode="median", align=True)
    np.testing.assert_allclose(out, BALLS, atol=1e-6, rtol=0)
    # without alignment the same maps give the wrong answer (the scale is 1.25 off)
    raw = db.method_a(lambda i: maps[i], uv, cam, radius, mode="median", align=False)
    assert np.abs(raw - BALLS).max() > 0.5


# ---- image border (earlier attempt crashed with IndexError at v = 719.6 of 720) -----------

@pytest.mark.parametrize("mode", ["median", "near"])
def test_border_pixels_never_raise(mode):
    db = _db()
    cam = make_cam()
    w, h = cam.width, cam.height
    rng = np.random.default_rng(0)
    dmap = 5 + rng.random((h, w))
    for uv in [(w - 0.4, h - 0.4), (-0.4, -0.4), (w - 0.4, -0.4), (-0.4, h - 0.4), (w - 0.5, h - 0.5)]:
        val = db.ball_depth(dmap, np.array(uv), 2.0, mode=mode)
        assert np.isnan(val) or np.isfinite(val)
        for align in (False, True):
            uvs = np.array([uv, uv])
            out = db.method_a(lambda i: dmap, uvs, cam, np.full(2, 2.0), mode=mode, align=align)
            assert out.shape == (2, 3)
            assert not np.isinf(out).any()


# ---- no torch -----------------------------------------------------------------------------

def test_depth_baseline_does_not_import_torch():
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    code = ("import sys, tennis3d.depth_baseline; "
            "assert 'torch' not in sys.modules, 'depth_baseline imported torch'")
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
