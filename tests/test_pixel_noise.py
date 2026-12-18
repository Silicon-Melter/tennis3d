"""physics_fit.pixel_noise: per-axis Gaussian pixel noise estimated from the 2D track alone."""

import numpy as np
import pytest

from tennis3d import physics_fit

FPS = 50
N = 120


def clean_track():
    """u and v are quadratics in time, each spanning a few hundred pixels."""
    t = np.arange(N) / FPS
    u = 200 + 500 * t - 60 * t**2
    v = 600 - 400 * t + 150 * t**2
    return np.column_stack((u, v))


def noisy(sigma, seed=0):
    rng = np.random.default_rng(seed)
    return clean_track() + rng.normal(0, sigma, (N, 2))


@pytest.mark.parametrize("sigma", [0.5, 1, 2, 4])
def test_estimate_within_25_percent(sigma):
    estimate = physics_fit.pixel_noise(noisy(sigma, seed=11), FPS)
    assert abs(estimate - sigma) <= 0.25 * sigma, (estimate, sigma)


def test_noise_free_track_gives_almost_zero():
    assert physics_fit.pixel_noise(clean_track(), FPS) < 0.05


def test_false_positives_do_not_break_the_estimate():
    rng = np.random.default_rng(5)
    uv = noisy(1.0, seed=5)
    bad = rng.choice(N, size=round(0.02 * N), replace=False)
    angle = rng.uniform(0, 2 * np.pi, len(bad))
    uv[bad] += 100 * np.column_stack((np.cos(angle), np.sin(angle)))
    estimate = physics_fit.pixel_noise(uv, FPS)
    assert abs(estimate - 1.0) <= 0.30, estimate


def test_missing_frames_are_tolerated():
    rng = np.random.default_rng(6)
    uv = noisy(2.0, seed=6)
    uv[rng.choice(N, size=round(0.2 * N), replace=False)] = np.nan
    estimate = physics_fit.pixel_noise(uv, FPS)
    assert abs(estimate - 2.0) <= 0.5, estimate


def test_no_run_of_seven_finite_frames_gives_nan():
    uv = noisy(1.0, seed=7)
    uv[6::7] = np.nan  # every run of finite frames has length 6
    assert np.isnan(physics_fit.pixel_noise(uv, FPS))


def test_short_track_gives_nan():
    assert np.isnan(physics_fit.pixel_noise(noisy(1.0, seed=8)[:6], FPS))


def test_all_nan_gives_nan():
    assert np.isnan(physics_fit.pixel_noise(np.full((N, 2), np.nan), FPS))
