import numpy as np
import pytest

from tennis3d.camera import sample_broadcast_camera
from tennis3d.court import net_height
from tennis3d.dataset import load_rally, save_rally
from tennis3d.metrics import (coverage, inout_accuracy, match_bounces, net_crossings, rmse_3d, summarize)
from tennis3d.observe import observe
from tennis3d.rally import generate_rally


# ---------------- rmse / coverage ----------------
def test_rmse_identical_zero():
    gt = np.random.default_rng(0).normal(size=(50, 3))
    assert rmse_3d(gt.copy(), gt) == 0.0


def test_rmse_constant_offset():
    gt = np.random.default_rng(1).normal(size=(40, 3))
    pred = gt + np.array([0.06, 0.08, 0.0])  # norm exactly 0.1
    assert rmse_3d(pred, gt) == pytest.approx(0.1, abs=1e-12)


def test_rmse_mixed_errors_is_root_mean_square():
    gt = np.zeros((2, 3))
    pred = np.array([[0.1, 0, 0], [0, 0.3, 0]])
    assert rmse_3d(pred, gt) == pytest.approx(np.sqrt((0.01 + 0.09) / 2), abs=1e-12)


def test_rmse_excludes_nan_frames():
    gt = np.zeros((4, 3))
    pred = np.array([[0.1, 0, 0], [np.nan] * 3, [0, 0.1, 0], [np.nan] * 3])
    assert rmse_3d(pred, gt) == pytest.approx(0.1, abs=1e-12)


def test_rmse_all_nan():
    assert np.isnan(rmse_3d(np.full((5, 3), np.nan), np.zeros((5, 3))))


def test_coverage():
    pred = np.array([[1, 2, 3], [np.nan] * 3, [0, 0, 0], [np.nan] * 3])
    assert coverage(pred) == pytest.approx(0.5)
    assert coverage(np.ones((7, 3))) == 1.0
    assert coverage(np.full((7, 3), np.nan)) == 0.0


# ---------------- bounce matching ----------------
def test_match_one_match_one_miss_one_spurious():
    gt = np.array([[0.0, 0.0], [10.0, 10.0]])
    pred = np.array([[0.3, 0.4], [30.0, 30.0]])
    err, missed, spurious = match_bounces(pred, gt, max_dist=2.0)
    np.testing.assert_allclose(err, [0.5], atol=1e-12)
    assert missed == 1 and spurious == 1


def test_match_extra_prediction_is_spurious():
    gt = np.array([[0.0, 0.0]])
    pred = np.array([[0.0, 1.5], [0.0, 1.0]])
    err, missed, spurious = match_bounces(pred, gt)
    np.testing.assert_allclose(err, [1.0], atol=1e-12)
    assert (missed, spurious) == (0, 1)


def test_match_missing_prediction_is_missed():
    gt = np.array([[0.0, 0.0], [5.0, 0.0]])
    pred = np.array([[5.0, 0.5]])
    err, missed, spurious = match_bounces(pred, gt)
    np.testing.assert_allclose(err, [0.5], atol=1e-12)
    assert (missed, spurious) == (1, 0)


def test_match_is_globally_optimal():
    # greedy nearest-first would pair g2-p1 (0.6) then g1-p2 (3.1 > max_dist); Hungarian gives 1.4 + 1.1
    gt = np.array([[0.0, 0.0], [2.0, 0.0]])
    pred = np.array([[1.4, 0.0], [3.1, 0.0]])
    err, missed, spurious = match_bounces(pred, gt, max_dist=2.0)
    np.testing.assert_allclose(np.sort(err), [1.1, 1.4], atol=1e-12)
    assert (missed, spurious) == (0, 0)


def test_match_max_dist_respected():
    err, missed, spurious = match_bounces(np.array([[1.0, 0.0]]), np.array([[0.0, 0.0]]), max_dist=0.5)
    assert len(err) == 0 and (missed, spurious) == (1, 1)


def test_inout_accuracy():
    assert inout_accuracy([True, False, True, True], [True, True, True, False]) == pytest.approx(0.5)
    assert inout_accuracy([True, False], [True, False]) == 1.0


# ---------------- net crossings ----------------
def test_net_crossing_straight_line():
    t = np.array([0.0, 1.0, 2.0, 3.0])
    xyz = np.array([[0, -2.0, 1.5], [0, -1.0, 1.5], [0, 1.0, 1.5], [0, 2.0, 1.5]])
    out = net_crossings(xyz, t)
    assert len(out) == 1
    time, x, clr = out[0]
    assert time == pytest.approx(1.5, abs=1e-12)
    assert x == pytest.approx(0.0, abs=1e-12)
    assert clr == pytest.approx(1.5 - 0.914, abs=1e-12)


def test_net_crossing_interpolates_x_and_z():
    # y: -1 -> 3 over t 0 -> 2, crossing at fraction 1/4: t=0.5, x=2+4/4=3, z=1+1/4
    xyz = np.array([[2.0, -1.0, 1.0], [6.0, 3.0, 2.0]])
    (time, x, clr), = net_crossings(xyz, np.array([0.0, 2.0]))
    assert time == pytest.approx(0.5, abs=1e-12)
    assert x == pytest.approx(3.0, abs=1e-12)
    assert clr == pytest.approx(1.25 - (0.914 + 0.156 * 3.0 / 6.4), abs=1e-12)


def test_net_crossing_none_and_two():
    t = np.arange(4.0)
    assert net_crossings(np.array([[0, -3.0, 1], [0, -2.0, 1], [0, -1.0, 1], [0, -0.5, 1]]), t) == []
    two = net_crossings(np.array([[0, -1.0, 2], [0, 1.0, 2], [0, 2.0, 2], [0, -2.0, 2]]), t)
    assert len(two) == 2
    assert two[0][0] == pytest.approx(0.5) and two[1][0] == pytest.approx(2.0 + 0.5)


# ---------------- summarize ----------------
@pytest.fixture(scope="module")
def gt(tmp_path_factory):
    rally = generate_rally(np.random.default_rng(31))
    cam = sample_broadcast_camera(np.random.default_rng(32))
    obs = observe(rally, cam, np.random.default_rng(33))
    p = tmp_path_factory.mktemp("m") / "r.npz"
    save_rally(p, rally, cam, obs)
    return load_rally(p)


def gt_bounces(gt):
    kinds = np.array([str(k) for k in gt["event_kind"]])
    return np.asarray(gt["event_xyz"])[kinds == "bounce"][:, :2]


def test_summarize_identical_prediction(gt):
    b = gt_bounces(gt)
    s = summarize(gt["xyz_gt"].copy(), gt, b.copy())
    assert s["rmse_m"] == pytest.approx(0.0, abs=1e-9)
    assert s["coverage"] == 1.0
    assert s["bounce_err_m_mean"] == pytest.approx(0.0, abs=1e-9)
    assert s["bounce_missed"] == 0 and s["bounce_spurious"] == 0
    assert s["netclear_err_m_mean"] == pytest.approx(0.0, abs=1e-9)


def test_summarize_without_bounces(gt):
    s = summarize(gt["xyz_gt"].copy(), gt)
    assert np.isnan(s["bounce_err_m_mean"])
    assert s["bounce_missed"] == 0 and s["bounce_spurious"] == 0
    assert s["rmse_m"] == pytest.approx(0.0, abs=1e-9)


def test_summarize_height_offset(gt):
    pred = gt["xyz_gt"] + np.array([0.0, 0.0, 0.1])
    s = summarize(pred, gt)
    assert s["rmse_m"] == pytest.approx(0.1, abs=1e-9)
    assert s["coverage"] == 1.0
    # same x and times at each crossing up to interpolation; clearance shifted by 0.1
    assert s["netclear_err_m_mean"] == pytest.approx(0.1, abs=1e-9)


def test_summarize_coverage_with_nan_frames(gt):
    pred = gt["xyz_gt"].copy()
    pred[::2] = np.nan
    s = summarize(pred, gt)
    assert s["coverage"] == pytest.approx(np.isfinite(pred[:, 0]).mean())
    assert s["coverage"] < 0.6
