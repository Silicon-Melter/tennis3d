"""Refine the learned tennis-ball reconstruction with the physics model."""

import numpy as np

from . import lift, physics_fit
from .calib import calibrate
from .camera import Camera


def fit(uv, conf, cam_or_kp, fps, events=None, *, img_size, net_kp_uv, hit_times,
        model) -> physics_fit.FitResult:
    """Fit a rally from learned positions, returning (N, 3) metres and contacts.

    Detections (N, 2), court keypoints (14, 2), net keypoints (3, 2), and
    img_size (width, height) are in pixels. Confidences have shape (N,), fps
    is in Hz, and hit times have shape (H,) in seconds. If hit_times is None,
    use the hit events. Fitted contact positions are in metres.
    """
    if isinstance(cam_or_kp, Camera):
        raise ValueError("method H requires image keypoints in place of a Camera")
    if hit_times is None and events is not None:
        events = tuple(events)

    xyz = lift.reconstruct(
        uv, conf, cam_or_kp, fps, events, img_size=img_size, net_kp_uv=net_kp_uv,
        hit_times=hit_times, model=model,
    )
    cam = calibrate(cam_or_kp, *img_size, net_kp_uv)
    if hit_times is None:
        hit_times = []
        for event in () if events is None else events:
            kind, time = (event["kind"], event["time"]) if isinstance(event, dict) else (
                event.kind, event.time,
            )
            if kind == "hit":
                hit_times.append(time)
    return physics_fit.fit_rally(uv, conf, cam, fps, hit_times, init_xyz=xyz)


def reconstruct(uv, conf, cam_or_kp, fps, events=None, *, img_size, net_kp_uv,
                hit_times, model) -> np.ndarray:
    """Return (N, 3) positions in metres from (N, 2) detections in pixels.

    Use (N,) confidences, court (14, 2) and net (3, 2) keypoints in pixels,
    fps in Hz, and hit times in seconds.
    """
    return fit(
        uv, conf, cam_or_kp, fps, events, img_size=img_size, net_kp_uv=net_kp_uv,
        hit_times=hit_times, model=model,
    ).xyz
