"""Hybrid C->B: a guess for the physics fit (init_xyz) and tennis3d.hybrid."""

from functools import lru_cache

import numpy as np
import pytest
import torch

from tennis3d import hybrid, physics_fit
from tennis3d.calib import calibrate
from tennis3d.camera import sample_broadcast_camera
from tennis3d.lift import LiftNet
from tennis3d.metrics import rmse_3d
from tennis3d.observe import observe
from tennis3d.rally import generate_rally

REALISTIC = dict(pix_sigma=1, dropout=0.1, false_pos_rate=0.02, hit_time_jitter=0.005, kp_sigma=1)
CLEAN = dict(pix_sigma=0, dropout=0, false_pos_rate=0, hit_time_jitter=0, kp_sigma=0)


@lru_cache(maxsize=None)
def scene(seed, realistic):
    """The standard rally recipe from interface.md."""
    noise = REALISTIC if realistic else CLEAN
    rng = np.random.default_rng(seed)
    rally = generate_rally(rng)
    size = ((1280, 720), (1920, 1080))[rng.integers(2)]
    camera = sample_broadcast_camera(rng, *size)
    obs = observe(rally, camera, rng, **noise)
    return rally, camera, size, obs


def clean_fit(init_xyz="absent"):
    rally, camera, _, obs = scene(3, False)
    kwargs = {} if isinstance(init_xyz, str) else {"init_xyz": init_xyz}
    return physics_fit.fit_rally(obs.uv, obs.conf, camera, rally.fps, obs.hit_times, **kwargs).xyz


def reset_stats():
    physics_fit.FIT_STATS["guided"] = 0
    physics_fit.FIT_STATS["fallback"] = 0


def realistic_fit(init_xyz="absent"):
    rally, _, size, obs = scene(7, True)
    camera = calibrate(obs.court_kp_uv, *size, obs.net_kp_uv)
    kwargs = {} if isinstance(init_xyz, str) else {"init_xyz": init_xyz}
    return physics_fit.fit_rally(obs.uv, obs.conf, camera, rally.fps, obs.hit_times, **kwargs).xyz


@pytest.fixture
def count_calls(monkeypatch):
    calls = {"n": 0}
    real = physics_fit.least_squares

    def counting(*args, **kwargs):
        calls["n"] += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(physics_fit, "least_squares", counting)
    return calls


def test_perfect_guess_is_within_1cm():
    rally = scene(3, False)[0]
    reset_stats()
    xyz = clean_fit(rally.xyz)
    assert rmse_3d(xyz, rally.xyz) < 0.01


def test_perfect_guess_needs_fewer_optimiser_calls(count_calls):
    rally = scene(3, False)[0]
    clean_fit(None)
    unguided = count_calls["n"]
    count_calls["n"] = 0
    clean_fit(rally.xyz)
    guided = count_calls["n"]
    assert unguided > 0
    assert guided < unguided, (guided, unguided)


def test_offset_guess_still_converges_and_is_used():
    rally = scene(3, False)[0]
    reset_stats()
    xyz = clean_fit(rally.xyz + 0.3)
    assert rmse_3d(xyz, rally.xyz) < 0.05
    assert physics_fit.FIT_STATS["guided"] > 0


def test_all_nan_guess_equals_no_guess():
    rally = scene(3, False)[0]
    reference = clean_fit(None)
    reset_stats()
    xyz = clean_fit(np.full_like(rally.xyz, np.nan))
    np.testing.assert_allclose(xyz, reference, atol=1e-9, equal_nan=True)
    assert physics_fit.FIT_STATS["guided"] == 0


def test_garbage_guess_is_no_worse_than_no_guess():
    rally = scene(7, True)[0]
    baseline = rmse_3d(realistic_fit(None), rally.xyz)
    garbage = rally.xyz + np.array([30.0, 40.0, 0.0])  # 50 m off
    guarded = rmse_3d(realistic_fit(garbage), rally.xyz)
    assert guarded <= 1.2 * baseline + 0.01, (guarded, baseline)


def test_none_guess_is_the_default_and_deterministic():
    default = realistic_fit()
    first = realistic_fit(None)
    second = realistic_fit(None)
    np.testing.assert_array_equal(first, default)
    np.testing.assert_array_equal(first, second)


def tiny_net():
    torch.manual_seed(0)
    return LiftNet(d_model=32, layers=1, heads=2).eval()


def test_reconstruct_refuses_a_camera():
    rally, camera, size, obs = scene(3, False)
    with pytest.raises(ValueError):
        hybrid.reconstruct(
            obs.uv, obs.conf, camera, rally.fps, img_size=size, net_kp_uv=obs.net_kp_uv,
            hit_times=obs.hit_times, model=tiny_net(),
        )


def test_untrained_network_falls_back_to_about_b():
    rally, _, size, obs = scene(7, True)
    context = dict(img_size=size, net_kp_uv=obs.net_kp_uv, hit_times=obs.hit_times)
    b = physics_fit.reconstruct(obs.uv, obs.conf, obs.court_kp_uv, rally.fps, **context)
    xyz = hybrid.reconstruct(
        obs.uv, obs.conf, obs.court_kp_uv, rally.fps, model=tiny_net(), **context,
    )
    assert xyz.shape == (len(obs.uv), 3)
    assert rmse_3d(xyz, rally.xyz) <= 1.2 * rmse_3d(b, rally.xyz) + 0.02
