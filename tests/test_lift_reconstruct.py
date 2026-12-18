"""Metre scaling in method C's reconstruct, with a stub network."""

import numpy as np
import torch
from torch import nn

from tennis3d.camera import sample_broadcast_camera
from tennis3d.court import COURT_KEYPOINTS_3D, NET_TOP_POINTS_3D
from tennis3d.lift import reconstruct
from tennis3d.lift_data import TARGET_SCALE


class OnesNet(nn.Module):
    """Predicts 1 for every coordinate of every frame."""

    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(()))

    def forward(self, x, mask):
        return torch.ones(x.shape[0], x.shape[1], 3, dtype=x.dtype, device=x.device) * self.scale


def test_outputs_target_scale_in_metres_from_first_hit():
    rng = np.random.default_rng(0)
    camera = sample_broadcast_camera(rng, 1280, 720)
    court = camera.project(COURT_KEYPOINTS_3D)
    net = camera.project(NET_TOP_POINTS_3D)
    n, fps = 60, 50.0
    uv = np.tile([640.0, 360.0], (n, 1))
    conf = np.ones(n)
    hit = 0.51  # frames 0..25 (t <= 0.50 s) come before it; frame 26 (0.52 s) is after

    xyz = reconstruct(
        uv, conf, court, fps, img_size=(1280, 720), net_kp_uv=net, hit_times=[hit],
        model=OnesNet(),
    )

    assert xyz.shape == (n, 3)
    assert np.isnan(xyz[:26]).all()
    expected = np.tile(np.array(TARGET_SCALE, dtype=float), (n - 26, 1))
    np.testing.assert_allclose(xyz[26:], expected, rtol=1e-6)
