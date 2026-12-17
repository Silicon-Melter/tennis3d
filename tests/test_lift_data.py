import numpy as np
import pytest

from tennis3d.camera import Camera
from tennis3d.court import COURT_KEYPOINTS_3D, NET_TOP_POINTS_3D
from tennis3d.lift_data import FEATURES, TARGET_SCALE, make_features, sample_training_rally


def test_constants():
    assert FEATURES == 43
    assert tuple(TARGET_SCALE) == (6.0, 12.0, 2.0)


def _norm(uv, w, h):
    return np.asarray(uv, dtype=np.float64) / w - np.array([0.5, 0.5 * h / w])


@pytest.fixture(scope="module")
def small_case():
    w, h = 200, 100
    uv = np.array([[50.0, 20.0], [np.nan, np.nan], [150.0, 80.0]])
    conf = np.array([0.9, 0.0, 0.5])
    court = np.stack([np.linspace(10, 190, 14), np.linspace(5, 95, 14)], axis=1)
    net = np.array([[20.0, 30.0], [100.0, 40.0], [180.0, 50.0]])
    out = make_features(uv, conf, court, net, np.array([0.5, 9.0]), 0.5, (w, h))
    return out, court, net, (w, h)


def test_make_features_shape_dtype(small_case):
    out = small_case[0]
    assert out.shape == (3, FEATURES)
    assert out.dtype == np.float32
    assert np.isfinite(out).all()


def test_make_features_columns(small_case):
    out = small_case[0]
    # frames are at t = 0, 2, 4 s (fps 0.5); hits at 0.5 s and 9 s
    expected = {
        0: [-0.25, -0.15, 0.9, 1.0, -0.05, None, 0.5 / 3, 0.005, 0.5],
        1: [0.0, 0.0, 0.0, 0.0, 0.15, 1.5 / 3, 1.0, 0.005, 0.5],      # missing; to_hit 7 s clipped
        2: [0.25, 0.15, 0.5, 1.0, 0.35, 1.0, 1.0, 0.005, 0.5],        # since_hit 3.5 s clipped
    }
    for row, values in expected.items():
        for col, value in enumerate(values):
            if value is None:  # since_hit before any hit is not specified
                continue
            assert out[row, col] == pytest.approx(value, abs=1e-6), (row, col)


def test_make_features_keypoints_repeated(small_case):
    out, court, net, (w, h) = small_case
    block = out[:, 9:]
    assert block.shape == (3, 34)
    kp = _norm(np.vstack((court, net)), w, h)
    interleaved = kp.reshape(-1)
    blocked = np.concatenate((kp[:, 0], kp[:, 1]))
    for row in block:
        assert (np.allclose(row, interleaved, atol=1e-6)
                or np.allclose(row, blocked, atol=1e-6))
    assert np.array_equal(block[0], block[1]) and np.array_equal(block[1], block[2])


def _cam(s):
    w, h = (int(x) for x in s["img_size"])
    return Camera(np.asarray(s["K"], float), np.asarray(s["R"], float),
                  np.asarray(s["t_cam"], float), w, h)


def _px(s):
    w, h = (int(x) for x in s["img_size"])
    f = s["features"]
    return np.stack([(f[:, 0] + 0.5) * w, (f[:, 1] + 0.5 * h / w) * w], axis=1)


def _kp_error(s, cam):
    w, h = cam.width, cam.height
    block = s["features"][0, 9:]
    want = np.vstack((cam.project(COURT_KEYPOINTS_3D), cam.project(NET_TOP_POINTS_3D)))
    got = np.stack([(block[0::2] + 0.5) * w, (block[1::2] + 0.5 * h / w) * w], axis=1)
    got_b = np.stack([(block[:17] + 0.5) * w, (block[17:] + 0.5 * h / w) * w], axis=1)
    return min(np.sqrt(np.mean((g - want) ** 2)) for g in (got, got_b))


def test_sample_shapes_dtype():
    s = sample_training_rally(np.random.default_rng(0))
    n = len(s["features"])
    assert s["features"].shape == (n, FEATURES)
    assert s["features"].dtype == np.float32
    assert s["xyz"].shape == (n, 3) and np.issubdtype(s["xyz"].dtype, np.floating)
    assert s["valid"].shape == (n,) and s["valid"].dtype == bool
    assert np.asarray(s["K"]).shape == (3, 3)
    assert np.asarray(s["R"]).shape == (3, 3)
    assert np.asarray(s["t_cam"]).shape == (3,)
    assert tuple(int(x) for x in s["img_size"]) in {(1280, 720), (1920, 1080)}
    assert np.isfinite(s["features"]).all()


def test_valid_starts_at_first_hit():
    for seed in range(5):
        s = sample_training_rally(np.random.default_rng(seed), noise="none")
        valid = s["valid"]
        first = int(np.argmax(valid))
        assert valid.any() and valid[first:].all() and not valid[:first].any()
        f = s["features"]
        fps = f[0, 7] * 100
        t_sec = f[:, 4] * 10
        # t is measured from the first hit, so it is within a frame of 0 at the first valid frame
        assert abs(t_sec[first]) <= 1.0 / fps + 1e-6
        assert (t_sec[:first] < 0).all()
        assert (t_sec[first + 1:] > 0).all()


def test_noise_none_matches_projection():
    for seed in range(4):
        s = sample_training_rally(np.random.default_rng(seed), noise="none")
        cam = _cam(s)
        proj = cam.project(s["xyz"])
        w, h = cam.width, cam.height
        in_img = (proj[:, 0] >= 0) & (proj[:, 0] < w) & (proj[:, 1] >= 0) & (proj[:, 1] < h)
        obs = s["features"][:, 3] == 1
        assert np.array_equal(obs, in_img)
        assert obs.sum() > 10
        np.testing.assert_allclose(_px(s)[obs], proj[obs], atol=0.05)
        assert (s["features"][obs, 2] > 0).all()
        assert (s["features"][~obs, :3] == 0).all()
        assert _kp_error(s, cam) < 0.05


def test_deterministic_for_seed():
    a = sample_training_rally(np.random.default_rng(7))
    b = sample_training_rally(np.random.default_rng(7))
    c = sample_training_rally(np.random.default_rng(8))
    for key in ("features", "xyz", "valid", "K", "R", "t_cam"):
        assert np.array_equal(np.asarray(a[key]), np.asarray(b[key])), key
    assert (a["features"].shape != c["features"].shape
            or not np.array_equal(a["features"], c["features"]))


def test_noise_ranges_over_50_samples():
    dropouts, pix_med, kp_rms, fp_frac = [], [], [], []
    for seed in range(50):
        s = sample_training_rally(np.random.default_rng(1000 + seed), noise="random")
        cam = _cam(s)
        f = s["features"]
        w, h = cam.width, cam.height
        proj = cam.project(s["xyz"])
        in_img = (proj[:, 0] >= 0) & (proj[:, 0] < w) & (proj[:, 1] >= 0) & (proj[:, 1] < h)
        n_in = max(int(in_img.sum()), 1)
        obs = f[:, 3] == 1
        dropouts.append(1 - obs[in_img].mean())
        assert dropouts[-1] <= 0.35 + 4 * np.sqrt(0.35 * 0.65 / n_in) + 0.05
        sel = obs & in_img
        res = np.linalg.norm(_px(s)[sel] - proj[sel], axis=1)
        outlier = res > 15  # more than 6 sigma of the largest pix_sigma: false positives
        fp_frac.append(outlier.mean())
        assert fp_frac[-1] <= 0.03 + 4 * np.sqrt(0.03 * 0.97 / n_in) + 0.01
        pix_med.append(np.median(res[~outlier]))
        kp_rms.append(_kp_error(s, cam))
    # median radial error of 2D gaussian noise is 1.177 sigma, sigma <= 2.5
    assert max(pix_med) <= 2.5 * 1.177 + 0.5
    assert max(pix_med) > 1.2           # noise really is drawn, up to near its upper bound
    assert max(kp_rms) <= 1.5 + 0.8
    assert max(kp_rms) > 0.7
    assert max(dropouts) > 0.15 and min(dropouts) < 0.15
    assert max(fp_frac) > 0.0
