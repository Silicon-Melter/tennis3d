"""Guided acceptance in fit_rally scales with the track's estimated pixel noise."""

from functools import lru_cache

import numpy as np
import pytest

from tennis3d import physics_fit
from tennis3d.camera import sample_broadcast_camera
from tennis3d.metrics import rmse_3d
from tennis3d.observe import observe
from tennis3d.rally import generate_rally

NOISY = dict(pix_sigma=4, dropout=0.1, false_pos_rate=0.02, hit_time_jitter=0.005, kp_sigma=1)
SEEDS = (3, 7)


@lru_cache(maxsize=None)
def scene(seed):
    """The standard rally recipe from tennis3d/bench.py, at 4 px noise."""
    rng = np.random.default_rng(seed)
    rally = generate_rally(rng)
    size = ((1280, 720), (1920, 1080))[rng.integers(2)]
    camera = sample_broadcast_camera(rng, *size)
    obs = observe(rally, camera, rng, **NOISY)
    return rally, camera, obs


def fit(seed, init_xyz):
    rally, camera, obs = scene(seed)  # the true camera, not a calibrated one
    return physics_fit.fit_rally(
        obs.uv, obs.conf, camera, rally.fps, obs.hit_times, init_xyz=init_xyz,
    ).xyz


@lru_cache(maxsize=None)
def unguided(seed):
    return fit(seed, None)


@pytest.mark.parametrize("seed", SEEDS)
def test_perfect_guess_is_accepted_at_4px_noise(seed):
    # With 4 px Gaussian noise per axis, even the exact trajectory leaves an
    # rms residual of about 4 px or more. A fixed 3 px acceptance limit would
    # therefore reject every guided shot (guided == 0). The limit has to scale
    # with the estimated noise.
    rally = scene(seed)[0]
    physics_fit.FIT_STATS["guided"] = 0
    physics_fit.FIT_STATS["fallback"] = 0
    fit(seed, rally.xyz)
    assert physics_fit.FIT_STATS["guided"] > 0, physics_fit.FIT_STATS


@pytest.mark.parametrize("seed", SEEDS)
def test_garbage_guess_is_no_worse_than_no_guess(seed):
    rally = scene(seed)[0]
    baseline = rmse_3d(unguided(seed), rally.xyz)
    garbage = rally.xyz + np.array([30.0, 40.0, 0.0])  # 50 m off
    guarded = rmse_3d(fit(seed, garbage), rally.xyz)
    assert guarded <= 1.2 * baseline + 0.02, (guarded, baseline)


def test_no_guess_is_deterministic():
    first = fit(SEEDS[0], None)
    second = fit(SEEDS[0], None)
    np.testing.assert_array_equal(first, second)
