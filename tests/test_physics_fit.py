from functools import lru_cache

import numpy as np
import pytest

from tennis3d.camera import sample_broadcast_camera
from tennis3d.metrics import rmse_3d
from tennis3d.observe import observe
from tennis3d.physics_fit import (
    FitResult, ShotFit, fit_rally, fitted_bounces, fitted_calls, reconstruct,
)
from tennis3d.rally import generate_rally

NOISELESS = (("pix_sigma", 0.0), ("dropout", 0.0), ("false_pos_rate", 0.0),
             ("hit_time_jitter", 0.0))
REALISTIC = (("pix_sigma", 1.0), ("dropout", 0.1), ("false_pos_rate", 0.02),
             ("hit_time_jitter", 0.005))


@lru_cache(maxsize=None)
def scene(seed, noise):
    rng = np.random.default_rng(seed)
    rally = generate_rally(rng)
    cam = sample_broadcast_camera(rng)
    obs = observe(rally, cam, rng, **dict(noise))
    return rally, cam, obs


@lru_cache(maxsize=None)
def fit_scene(seed, noise):
    rally, cam, obs = scene(seed, noise)
    return fit_rally(obs.uv, obs.conf, cam, rally.fps, obs.hit_times)


def true_first_bounces(rally):
    """xy of the bounce event that directly follows each hit event."""
    out = []
    for i, ev in enumerate(rally.events[:-1]):
        if ev.kind == "hit" and rally.events[i + 1].kind == "bounce":
            out.append(rally.events[i + 1].xyz[:2])
    return np.array(out)


def rmse_from_first_hit(rally, xyz, hit_times):
    k = int(np.ceil(np.min(hit_times) * rally.fps - 1e-9))
    return rmse_3d(xyz[k:], rally.xyz[k:])


def shot_bounce_errors(rally, result):
    truth = true_first_bounces(rally)
    assert len(truth) == len(result.shots)
    return [
        np.linalg.norm(s.bounce_xyz[:2] - gt) if np.isfinite(s.bounce_xyz).all() else np.inf
        for s, gt in zip(result.shots, truth)
    ]


def test_noise_free_exact():
    for seed in range(10):
        rally, cam, obs = scene(seed, NOISELESS)
        res = fit_scene(seed, NOISELESS)
        assert len(res.shots) == len(obs.hit_times) == len(rally.shot_is_in)
        err = rmse_from_first_hit(rally, res.xyz, obs.hit_times)
        assert err < 0.02, (seed, err)
        fitted = fitted_bounces(res)
        for gt in true_first_bounces(rally):
            assert len(fitted) > 0 and np.min(np.linalg.norm(fitted - gt, axis=1)) < 0.02, seed
        assert fitted_calls(res) == list(rally.shot_is_in), seed


def test_realistic_noise():
    rmses, bounce_errs, correct, total = [], [], 0, 0
    fp_total = fp_rejected = 0
    for seed in range(20):
        rally, cam, obs = scene(seed, REALISTIC)
        res = fit_scene(seed, REALISTIC)
        rmses.append(rmse_from_first_hit(rally, res.xyz, obs.hit_times))
        bounce_errs += shot_bounce_errors(rally, res)
        calls = fitted_calls(res)
        assert len(calls) == len(rally.shot_is_in)
        correct += sum(c == g for c, g in zip(calls, rally.shot_is_in))
        total += len(rally.shot_is_in)
        fp = obs.is_false_pos
        fp_total += int(fp.sum())
        fp_rejected += int((fp & ~res.inlier).sum())
    assert np.median(rmses) < 0.25, np.median(rmses)
    assert np.median(bounce_errs) < 0.25, np.median(bounce_errs)
    assert correct / total >= 0.85, correct / total
    assert fp_total > 0
    assert fp_rejected / fp_total >= 0.8, fp_rejected / fp_total


def test_heavy_dropout():
    noise = (("pix_sigma", 2.0), ("dropout", 0.3))
    rmses = []
    for seed in range(20):
        rally, cam, obs = scene(seed, noise)
        res = fit_scene(seed, noise)
        rmses.append(rmse_from_first_hit(rally, res.xyz, obs.hit_times))
    assert np.median(rmses) < 0.40, np.median(rmses)


def test_calibrated_camera():
    noise = REALISTIC + (("kp_sigma", 1.0),)
    rmses = []
    for seed in range(20):
        rally, cam, obs = scene(seed, noise)
        xyz = reconstruct(obs.uv, obs.conf, obs.court_kp_uv, rally.fps,
                          img_size=(cam.width, cam.height), net_kp_uv=obs.net_kp_uv,
                          hit_times=obs.hit_times)
        rmses.append(rmse_from_first_hit(rally, xyz, obs.hit_times))
    assert np.median(rmses) < 0.35, np.median(rmses)


def test_output_contract():
    rally, cam, obs = scene(0, REALISTIC)
    hits = np.sort(obs.hit_times)
    assert len(hits) >= 2
    late = hits[1:]  # first shot has no hit time: its frames must be NaN
    res = fit_rally(obs.uv, obs.conf, cam, rally.fps, late)
    assert isinstance(res, FitResult)
    n = len(obs.uv)
    assert res.xyz.shape == (n, 3)
    assert res.inlier.shape == (n,) and res.inlier.dtype == bool
    k = int(np.ceil(late[0] * rally.fps))
    assert k > 0
    assert np.isnan(res.xyz[:k]).all()
    assert np.isfinite(res.xyz[k + 2:]).any()
    assert len(res.shots) == len(late)
    for shot in res.shots:
        assert isinstance(shot, ShotFit)
        assert np.shape(shot.pos0) == (3,)
        assert np.shape(shot.vel0) == (3,)
        assert np.shape(shot.spin) == (3,)
        assert np.shape(shot.bounce_xyz) == (3,)
        for name in ("t_hit", "bounce_time", "rms_px", "n_obs"):
            assert hasattr(shot, name)
    assert len(fitted_calls(res)) == len(res.shots)
    assert fitted_bounces(res).ndim == 2 and fitted_bounces(res).shape[1] == 2


def test_shot_with_few_observations_is_nan():
    rally, cam, obs = scene(0, NOISELESS)
    hits = np.sort(obs.hit_times)
    assert len(hits) >= 2
    f = rally.fps
    a, b = int(np.ceil(hits[0] * f)), int(np.ceil(hits[1] * f))
    uv = obs.uv.copy()
    uv[a + 4:b] = np.nan  # at most 4 observations remain in shot 0
    conf = np.where(np.isfinite(uv[:, 0]), 1.0, 0.0)
    res = fit_rally(uv, conf, cam, f, obs.hit_times)
    assert np.isnan(res.xyz[a:b]).all()
    assert res.shots[0].n_obs < 6
    assert np.isnan(res.shots[0].pos0).all()
    assert np.isfinite(res.xyz[b:]).any()  # other shots still fitted


def test_reconstruct_camera_and_keypoints():
    rally, cam, obs = scene(1, NOISELESS)
    ref = fit_rally(obs.uv, obs.conf, cam, rally.fps, obs.hit_times).xyz
    xyz = reconstruct(obs.uv, obs.conf, cam, rally.fps, hit_times=obs.hit_times)
    assert xyz.shape == (len(obs.uv), 3)
    assert np.allclose(xyz, ref, equal_nan=True)

    xyz_kp = reconstruct(obs.uv, obs.conf, obs.court_kp_uv, rally.fps,
                         img_size=(cam.width, cam.height), net_kp_uv=obs.net_kp_uv,
                         hit_times=obs.hit_times)
    assert xyz_kp.shape == xyz.shape
    assert rmse_from_first_hit(rally, xyz_kp, obs.hit_times) < 0.02


def test_reconstruct_hit_times_from_events():
    rally, cam, obs = scene(2, NOISELESS)
    a = reconstruct(obs.uv, obs.conf, cam, rally.fps, events=rally.events)
    b = reconstruct(obs.uv, obs.conf, cam, rally.fps, hit_times=obs.hit_times)
    assert np.isfinite(a).any()
    assert np.allclose(a, b, equal_nan=True, atol=1e-6)


def test_reconstruct_keypoints_need_img_size():
    rally, cam, obs = scene(1, NOISELESS)
    with pytest.raises(Exception):
        reconstruct(obs.uv, obs.conf, obs.court_kp_uv, rally.fps, hit_times=obs.hit_times)
