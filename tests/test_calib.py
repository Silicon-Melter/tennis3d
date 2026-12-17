import numpy as np
import pytest

from tennis3d.calib import calibrate, calibration_error
from tennis3d.camera import sample_broadcast_camera
from tennis3d.court import COURT_KEYPOINTS_3D, NET_TOP_POINTS_3D

W, H = 1280, 720
SEEDS = [0, 1, 2, 3, 4, 5]
ALL_POINTS = np.vstack((COURT_KEYPOINTS_3D, NET_TOP_POINTS_3D))


def truth(seed):
    return sample_broadcast_camera(np.random.default_rng(seed), W, H)


def keypoints(cam):
    return cam.project(COURT_KEYPOINTS_3D), cam.project(NET_TOP_POINTS_3D)


@pytest.mark.parametrize("seed", SEEDS)
def test_noise_free_recovers_camera(seed):
    cam = truth(seed)
    court, net = keypoints(cam)
    est = calibrate(court, W, H, net)
    assert abs(est.K[0, 0] - cam.K[0, 0]) / cam.K[0, 0] < 1e-4
    assert np.linalg.norm(est.center() - cam.center()) < 1e-3
    assert np.abs(est.project(ALL_POINTS) - cam.project(ALL_POINTS)).max() < 1e-3
    assert np.allclose(est.R @ est.R.T, np.eye(3), atol=1e-9)
    assert np.linalg.det(est.R) == pytest.approx(1.0, abs=1e-9)
    assert (est.width, est.height) == (W, H)


@pytest.mark.parametrize("seed", SEEDS)
def test_missing_court_keypoints(seed):
    cam = truth(seed)
    court, net = keypoints(cam)
    rng = np.random.default_rng(100 + seed)
    court = court.copy()
    court[rng.choice(14, size=4, replace=False)] = np.nan
    assert np.isfinite(court).all(axis=1).sum() == 10
    est = calibrate(court, W, H, net)
    assert abs(est.K[0, 0] - cam.K[0, 0]) / cam.K[0, 0] < 1e-3
    assert np.linalg.norm(est.center() - cam.center()) < 0.01
    assert np.abs(est.project(ALL_POINTS) - cam.project(ALL_POINTS)).max() < 0.05


def test_too_few_keypoints_raises():
    court, net = keypoints(truth(0))
    court = court.copy()
    court[5:] = np.nan  # 5 finite
    with pytest.raises(ValueError):
        calibrate(court, W, H, net)
    with pytest.raises(ValueError):
        calibrate(court, W, H)


def test_noisy_keypoints_stay_close():
    centre_err, focal_err = [], []
    for seed in range(30):
        cam = truth(seed)
        rng = np.random.default_rng(1000 + seed)
        court, net = keypoints(cam)
        est = calibrate(court + rng.normal(0, 1, court.shape), W, H,
                        net + rng.normal(0, 1, net.shape))
        centre_err.append(np.linalg.norm(est.center() - cam.center()))
        focal_err.append(abs(est.K[0, 0] - cam.K[0, 0]) / cam.K[0, 0])
    assert np.median(centre_err) < 0.5
    assert np.median(focal_err) < 0.03


def test_calibration_error():
    cam = truth(0)
    court, net = keypoints(cam)
    est = calibrate(court, W, H, net)
    assert calibration_error(est, court, net) < 1e-3
    assert calibration_error(cam, court, net) < 1e-9
    partial = court.copy()
    partial[:3] = np.nan
    assert calibration_error(cam, partial) < 1e-9

    errors = []
    for seed in range(30):
        cam = truth(seed)
        rng = np.random.default_rng(2000 + seed)
        court, net = keypoints(cam)
        court = court + rng.normal(0, 1, court.shape)
        net = net + rng.normal(0, 1, net.shape)
        est = calibrate(court, W, H, net)
        errors.append(calibration_error(est, court, net))
    assert 0.5 < np.median(errors) < 1.5
