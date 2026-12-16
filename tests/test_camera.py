import numpy as np
import pytest

from tennis3d.camera import Camera, sample_broadcast_camera
from tennis3d.court import COURT_KEYPOINTS_3D, NET_TOP_POINTS_3D, HALF_LENGTH

F, W, H = 1000.0, 1280, 720


def hand_cam():
    return Camera.look_at(np.array([0.0, -20.0, 10.0]), np.array([0.0, 0.0, 0.0]), F, W, H)


def test_look_at_hand_matrices():
    cam = hand_cam()
    s5 = np.sqrt(5.0)
    np.testing.assert_allclose(cam.K, [[F, 0, 640], [0, F, 360], [0, 0, 1]], atol=1e-9)
    np.testing.assert_allclose(cam.R, [[1, 0, 0], [0, -1 / s5, -2 / s5], [0, 2 / s5, -1 / s5]], atol=1e-12)
    np.testing.assert_allclose(cam.t, [0, 0, np.sqrt(500.0)], atol=1e-12)
    assert (cam.width, cam.height) == (W, H)


def test_hand_projections():
    cam = hand_cam()
    uv = cam.project(np.array([[0, 0, 0.0], [0, 0, 1.0], [1.0, 0, 0]]))
    np.testing.assert_allclose(uv[0], [640, 360], atol=1e-9)
    s5 = np.sqrt(5.0)
    # point above target: Xc = (0, -2/sqrt5, sqrt500 - 1/sqrt5)
    assert uv[1, 0] == pytest.approx(640, abs=1e-9)
    assert uv[1, 1] == pytest.approx(360 + F * (-2 / s5) / (np.sqrt(500.0) - 1 / s5), abs=1e-9)
    assert uv[1, 1] < 360
    # point at +x: Xc = (1, 0, sqrt500)
    assert uv[2, 0] == pytest.approx(640 + F / np.sqrt(500.0), abs=1e-9)
    assert uv[2, 1] == pytest.approx(360, abs=1e-9)


def test_center_equals_eye():
    eye = np.array([1.2, -19.0, 7.5])
    cam = Camera.look_at(eye, np.array([0.3, 2.0, 0.0]), 900.0, W, H, roll=0.02)
    np.testing.assert_allclose(cam.center(), eye, atol=1e-12)
    np.testing.assert_allclose(hand_cam().center(), [0, -20, 10], atol=1e-12)


def test_rotation_orthonormal_det_one():
    rng = np.random.default_rng(0)
    cams = [hand_cam(), Camera.look_at(np.array([1.0, -18, 6]), np.array([0, 1.0, 0]), 800., W, H, roll=0.03)]
    cams += [sample_broadcast_camera(rng) for _ in range(5)]
    for c in cams:
        np.testing.assert_allclose(c.R @ c.R.T, np.eye(3), atol=1e-12)
        assert np.linalg.det(c.R) == pytest.approx(1.0, abs=1e-12)


def test_ray_project_roundtrip():
    rng = np.random.default_rng(3)
    cam = Camera.look_at(np.array([1.0, -18.0, 8.0]), np.array([0.0, 1.0, 0.0]), 900.0, W, H, roll=0.05)
    X = np.column_stack([rng.uniform(-10, 10, 200), rng.uniform(-14, 14, 200), rng.uniform(0, 6, 200)])
    uv = cam.project(X)
    assert np.all(np.isfinite(uv))
    o, d = cam.ray(uv)
    np.testing.assert_allclose(o, cam.center(), atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(d, axis=1), 1.0, atol=1e-12)
    rel = X - o
    dist = np.linalg.norm(rel - np.sum(rel * d, axis=1, keepdims=True) * d, axis=1)
    assert dist.max() < 1e-9
    assert np.all(np.sum(rel * d, axis=1) > 0)  # in front of the camera


def test_points_behind_are_nan():
    cam = hand_cam()
    fwd = np.array([0, 20.0, -10.0]) / np.sqrt(500.0)
    behind = cam.center() - 5.0 * fwd + np.array([0.5, 0.0, 0.0])
    uv = cam.project(np.array([behind, [0, 0, 0.0]]))
    assert np.all(np.isnan(uv[0]))
    assert np.all(np.isfinite(uv[1]))


def test_sample_broadcast_camera_constraints():
    pts = np.vstack([COURT_KEYPOINTS_3D, NET_TOP_POINTS_3D])
    for seed in range(50):
        cam = sample_broadcast_camera(np.random.default_rng(seed))
        assert (cam.width, cam.height) == (1280, 720)
        e = cam.center()
        assert -1.5 - 1e-9 <= e[0] <= 1.5 + 1e-9
        assert -HALF_LENGTH - 18 - 1e-9 <= e[1] <= -HALF_LENGTH - 6 + 1e-9
        assert 4 - 1e-9 <= e[2] <= 12 + 1e-9
        uv = cam.project(pts)
        assert np.all(np.isfinite(uv))
        assert np.all(uv[:, 0] >= 0.05 * 1280 - 1e-6) and np.all(uv[:, 0] <= 0.95 * 1280 + 1e-6)
        assert np.all(uv[:, 1] >= 0.05 * 720 - 1e-6) and np.all(uv[:, 1] <= 0.95 * 720 + 1e-6)
        # f = f_max * U(0.85, 1): the most extreme point sits at 85%..100% of the allowed half-extent
        ratio = max(np.abs(uv[:, 0] - 640).max() / (0.45 * 1280), np.abs(uv[:, 1] - 360).max() / (0.45 * 720))
        assert 0.85 - 1e-6 <= ratio <= 1 + 1e-6
        assert cam.K[0, 0] == pytest.approx(cam.K[1, 1])
        assert cam.K[0, 2] == pytest.approx(640) and cam.K[1, 2] == pytest.approx(360)


def test_sample_broadcast_camera_deterministic_and_varied():
    a = sample_broadcast_camera(np.random.default_rng(5))
    b = sample_broadcast_camera(np.random.default_rng(5))
    c = sample_broadcast_camera(np.random.default_rng(6))
    np.testing.assert_array_equal(a.K, b.K)
    np.testing.assert_array_equal(a.R, b.R)
    np.testing.assert_array_equal(a.t, b.t)
    assert not np.allclose(a.t, c.t)
