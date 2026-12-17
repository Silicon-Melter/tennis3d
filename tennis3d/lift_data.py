"""Generate synthetic training inputs for monocular lifting."""

import numpy as np

from .camera import sample_broadcast_camera
from .observe import observe
from .rally import generate_rally


FEATURES = 9 + 34
TARGET_SCALE = (6.0, 12.0, 2.0)


def make_features(uv, conf, court_kp_uv, net_kp_uv, hit_times, fps, img_size):
    """Encode pixel detections (N, 2), confidences (N,), and image landmarks.

    Court and net landmarks have shapes (14, 2) and (3, 2). Input hit times
    (H,) are in seconds, fps is in Hz, and img_size is (width, height) in
    pixels. Return normalized float32 features of shape (N, FEATURES).
    """
    uv = np.asarray(uv)
    conf = np.asarray(conf)
    hits = np.sort(np.asarray(hit_times, dtype=float))
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be positive and finite")
    if not np.isfinite(hits).all():
        raise ValueError("hit times must be finite")

    width, height = img_size
    aspect = height / width
    center = np.array([0.5, 0.5 * aspect])
    observed = np.isfinite(uv).all(axis=1) & np.isfinite(conf) & (conf > 0)
    times = np.arange(len(uv)) / fps

    features = np.zeros((len(uv), FEATURES), dtype=np.float32)
    features[observed, :2] = uv[observed] / width - center
    features[observed, 2] = conf[observed]
    features[:, 3] = observed
    features[:, 5:7] = 1.0
    if len(hits):
        features[:, 4] = (times - hits[0]) / 10
        previous = np.searchsorted(hits, times, side="right") - 1
        following = np.searchsorted(hits, times, side="left")
        since_hit = previous >= 0
        to_hit = following < len(hits)
        features[since_hit, 5] = np.clip(times[since_hit] - hits[previous[since_hit]], 0, 3) / 3
        features[to_hit, 6] = np.clip(hits[following[to_hit]] - times[to_hit], 0, 3) / 3
    features[:, 7] = fps / 100
    features[:, 8] = aspect
    keypoints = np.concatenate((court_kp_uv, net_kp_uv))
    features[:, 9:] = (keypoints / width - center).ravel()
    return features


def sample_training_rally(rng, noise="random"):
    """Sample features (N, FEATURES) and metric truth xyz (N, 3).

    The boolean vectors valid and is_false_pos have shape (N,). Camera
    matrices K and R have shape (3, 3) and translation t_cam (3,) is in
    metres. Intrinsics and image size (width, height) use pixels.
    """
    if noise == "random":
        noise_args = dict(
            pix_sigma=rng.uniform(0, 2.5),
            dropout=rng.uniform(0, 0.35),
            false_pos_rate=rng.uniform(0, 0.03),
            kp_sigma=rng.uniform(0, 1.5),
            hit_time_jitter=rng.uniform(0, 0.01),
        )
    elif noise == "none":
        noise_args = {}
    else:
        raise ValueError("noise must be 'random' or 'none'")

    rally = generate_rally(rng)
    img_size = ((1280, 720), (1920, 1080))[rng.integers(2)]
    cam = sample_broadcast_camera(rng, *img_size)
    obs = observe(rally, cam, rng, **noise_args)
    first_hit = next(event.time for event in rally.events if event.kind == "hit")
    return {
        "features": make_features(
            obs.uv, obs.conf, obs.court_kp_uv, obs.net_kp_uv, obs.hit_times, rally.fps, img_size,
        ),
        "xyz": rally.xyz.astype(np.float32),
        "valid": rally.t >= first_hit,
        "is_false_pos": obs.is_false_pos,
        "K": cam.K,
        "R": cam.R,
        "t_cam": cam.t,
        "img_size": img_size,
    }
