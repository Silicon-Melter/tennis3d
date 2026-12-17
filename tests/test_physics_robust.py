"""Tail-of-the-distribution tests for fit_rally (seeds 100000+)."""
import time

import numpy as np
import pytest

from tennis3d.camera import sample_broadcast_camera
from tennis3d.metrics import rmse_3d
from tennis3d.observe import observe
from tennis3d.physics_fit import FitResult, fit_rally
from tennis3d.rally import generate_rally

BASE = 100000
NOISELESS = dict(pix_sigma=0.0, dropout=0.0, false_pos_rate=0.0, hit_time_jitter=0.0)
REALISTIC = dict(pix_sigma=1.0, dropout=0.1, false_pos_rate=0.02, hit_time_jitter=0.005)
HEAVY = dict(pix_sigma=2.0, dropout=0.3)


def make_scene(seed, noise):
    rng = np.random.default_rng(seed)
    rally = generate_rally(rng)
    cam = sample_broadcast_camera(rng)
    obs = observe(rally, cam, rng, **noise)
    return rally, cam, obs


def true_first_bounces(rally):
    out = []
    for i, ev in enumerate(rally.events[:-1]):
        if ev.kind == "hit" and rally.events[i + 1].kind == "bounce":
            out.append(rally.events[i + 1].xyz[:2])
    return np.array(out)


def rmse_from_first_hit(rally, xyz, hit_times):
    k = int(np.ceil(np.min(hit_times) * rally.fps - 1e-9))
    return rmse_3d(xyz[k:], rally.xyz[k:])


def run(seeds, noise):
    rows = []
    for seed in seeds:
        rally, cam, obs = make_scene(seed, noise)
        t0 = time.perf_counter()
        res = fit_rally(obs.uv, obs.conf, cam, rally.fps, obs.hit_times)
        dt = time.perf_counter() - t0
        rows.append((rally, obs, res, dt))
    return rows


@pytest.fixture(scope="module")
def realistic():
    return run(range(BASE, BASE + 40), REALISTIC)


@pytest.fixture(scope="module")
def heavy():
    return run(range(BASE + 1000, BASE + 1030), HEAVY)


def rmses(rows):
    return np.array([rmse_from_first_hit(r, res.xyz, o.hit_times) for r, o, res, _ in rows])


def test_realistic_tail(realistic):
    e = rmses(realistic)
    assert e.max() < 1.0, (e.max(), np.argsort(e)[-3:])
    assert np.percentile(e, 90) < 0.25, np.percentile(e, 90)
    assert np.median(e) < 0.15, np.median(e)


def test_bounce_recovery(realistic):
    good = total = 0
    for rally, obs, res, _ in realistic:
        truth = true_first_bounces(rally)
        assert len(truth) == len(res.shots)
        for s, gt in zip(res.shots[:-1], truth[:-1]):
            total += 1
            b = np.asarray(s.bounce_xyz)
            good += bool(np.isfinite(b).all() and np.linalg.norm(b[:2] - gt) < 0.5)
    assert total > 0
    assert good / total >= 0.97, (good, total)


def test_heavy_noise_tail(heavy):
    e = rmses(heavy)
    assert np.percentile(e, 90) < 0.6, np.percentile(e, 90)
    assert e.max() < 2.0, e.max()


def test_noise_free_exact():
    e = rmses(run(range(BASE + 2000, BASE + 2010), NOISELESS))
    assert (e < 0.02).all(), e


def test_assume_bounce_false_accepted():
    rally, cam, obs = make_scene(BASE + 3000, REALISTIC)
    a = fit_rally(obs.uv, obs.conf, cam, rally.fps, obs.hit_times, assume_bounce=False)
    b = fit_rally(obs.uv, obs.conf, cam, rally.fps, obs.hit_times)
    assert isinstance(a, FitResult)
    assert a.xyz.shape == b.xyz.shape == (len(obs.uv), 3)
    assert a.inlier.shape == b.inlier.shape
    assert len(a.shots) == len(b.shots) == len(obs.hit_times)


def test_runtime(realistic):
    mean = np.mean([dt for *_, dt in realistic])
    assert mean < 20.0, mean
