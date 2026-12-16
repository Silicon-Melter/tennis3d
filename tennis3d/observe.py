"""Project rallies into one camera and simulate noisy detections."""

from dataclasses import dataclass

import numpy as np

from .court import COURT_KEYPOINTS_3D, NET_TOP_POINTS_3D


@dataclass
class Observation:
    """Ball and keypoint locations in pixels, detection flags, and hit times in seconds."""

    uv: np.ndarray
    conf: np.ndarray
    is_false_pos: np.ndarray
    court_kp_uv: np.ndarray
    net_kp_uv: np.ndarray
    hit_times: np.ndarray


def _in_image(uv, cam):
    return (
        (uv[:, 0] >= 0) & (uv[:, 0] < cam.width)
        & (uv[:, 1] >= 0) & (uv[:, 1] < cam.height)
    )


def observe(
    rally, cam, rng, pix_sigma=0.0, dropout=0.0, false_pos_rate=0.0, kp_sigma=0.0,
    hit_time_jitter=0.0,
) -> Observation:
    """Observe a rally with spatial standard deviations in pixels and timing jitter in seconds."""
    uv = cam.project(rally.xyz)
    if pix_sigma:
        uv += rng.normal(0, pix_sigma, size=uv.shape)
    in_image = _in_image(uv, cam)
    detected = in_image.copy()
    if dropout:
        detected[detected] = rng.random(np.count_nonzero(detected)) >= dropout
    uv[~detected] = np.nan
    conf = detected.astype(np.float64)
    false_pos = np.zeros(len(uv), dtype=bool)
    if false_pos_rate:
        false_pos[detected] = rng.random(np.count_nonzero(detected)) < false_pos_rate
        count = np.count_nonzero(false_pos)
        uv[false_pos] = rng.uniform(0, [cam.width, cam.height], size=(count, 2))
        conf[false_pos] = rng.uniform(0.3, 1, size=count)

    court = cam.project(COURT_KEYPOINTS_3D)
    net = cam.project(NET_TOP_POINTS_3D)
    if kp_sigma:
        court += rng.normal(0, kp_sigma, size=court.shape)
        net += rng.normal(0, kp_sigma, size=net.shape)
    hits = np.array([event.time for event in rally.events if event.kind == "hit"], dtype=np.float64)
    if hit_time_jitter:
        hits += rng.normal(0, hit_time_jitter, size=hits.shape)
    observation = Observation(uv, conf, false_pos, court, net, hits)
    # Dropout erases this mask from uv, so retain it for dataset serialization.
    observation._visible_before_dropout = in_image
    return observation
