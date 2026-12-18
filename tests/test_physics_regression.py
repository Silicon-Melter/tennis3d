"""Pinned regression for method B on rally 11029 (the rally PR #5 fixed)."""

import numpy as np

from tennis3d import physics_fit
from tennis3d.camera import sample_broadcast_camera
from tennis3d.metrics import rmse_3d
from tennis3d.observe import observe
from tennis3d.rally import generate_rally

REALISTIC = dict(pix_sigma=1, dropout=0.1, false_pos_rate=0.02, hit_time_jitter=0.005, kp_sigma=1)


def test_rally_11029_rmse_below_quarter_metre():
    rng = np.random.default_rng(11029)
    rally = generate_rally(rng)
    size = ((1280, 720), (1920, 1080))[rng.integers(2)]
    camera = sample_broadcast_camera(rng, *size)
    obs = observe(rally, camera, rng, **REALISTIC)

    xyz = physics_fit.reconstruct(
        obs.uv, obs.conf, obs.court_kp_uv, rally.fps,
        img_size=size, net_kp_uv=obs.net_kp_uv, hit_times=obs.hit_times,
    )

    # The lead measured 0.116 m with the current code and 0.658 m with the code
    # before PR #5 (6f763de), on both ARM and x86. 0.25 m separates the two on
    # purpose; do not tighten it.
    assert rmse_3d(xyz, rally.xyz) < 0.25
