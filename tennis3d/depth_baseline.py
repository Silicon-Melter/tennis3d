"""Zero-shot monocular-depth baseline (method A) for 3D ball localisation. NumPy only."""

import numpy as np

from .court import DOUBLES_HALF_WIDTH, HALF_LENGTH
from .physics import BALL_RADIUS


def pixel_index(uv, width, height):
    """Round sub-pixel (u, v) to (col, row) clipped to the image; None if more than 0.5 px outside."""
    u, v = float(uv[0]), float(uv[1])
    if not (np.isfinite(u) and np.isfinite(v)):
        return None
    if u < -0.5 or v < -0.5 or u > width - 0.5 or v > height - 0.5:
        return None
    col = min(max(int(np.floor(u + 0.5)), 0), width - 1)
    row = min(max(int(np.floor(v + 0.5)), 0), height - 1)
    return col, row


def ball_depth(depth_map, uv, radius_px, mode="median") -> float:
    """Read the predicted depth at the ball from pixels within max(1.5, 1.5 * radius_px) px of uv.

    Pixel (col, row) has its centre at (u, v) = (col, row). mode "median" takes the median;
    "near" takes the 10th percentile, since the ball is in front of its background.
    Returns NaN if uv is NaN or no finite pixel qualifies.
    """
    if mode not in ("median", "near"):
        raise ValueError(f"unknown mode {mode!r}")
    depth_map = np.asarray(depth_map)
    uv = np.asarray(uv, dtype=np.float64)
    if not np.isfinite(uv).all() or not np.isfinite(radius_px):
        return float("nan")
    height, width = depth_map.shape
    reach = max(1.5, 1.5 * float(radius_px))
    u, v = uv
    c0, c1 = max(int(np.ceil(u - reach)), 0), min(int(np.floor(u + reach)), width - 1)
    r0, r1 = max(int(np.ceil(v - reach)), 0), min(int(np.floor(v + reach)), height - 1)
    if c0 > c1 or r0 > r1:
        return float("nan")
    cols, rows = np.arange(c0, c1 + 1), np.arange(r0, r1 + 1)
    inside = (cols[None, :] - u) ** 2 + (rows[:, None] - v) ** 2 <= reach**2
    values = depth_map[r0:r1 + 1, c0:c1 + 1][inside].astype(np.float64)
    values = values[np.isfinite(values)]
    if not values.size:
        return float("nan")
    if mode == "median":
        return float(np.median(values))
    return float(np.percentile(values, 10))


def backproject(cam, uv, z_cam) -> np.ndarray:
    """Return the court-frame point on each pixel's ray at camera-frame depth z_cam in metres."""
    uv = np.asarray(uv, dtype=np.float64).reshape(-1, 2)
    z_cam = np.asarray(z_cam, dtype=np.float64).reshape(-1)
    xyz = np.full((len(uv), 3), np.nan)
    valid = np.isfinite(uv).all(axis=1) & np.isfinite(z_cam)
    if valid.any():
        pixels = np.column_stack((uv[valid], np.ones(valid.sum())))
        points = np.linalg.solve(cam.K, pixels.T).T * z_cam[valid, None]
        xyz[valid] = (points - cam.t) @ cam.R
    return xyz


def _ground_rays(cam):
    """Return the camera-frame ray parameter (= camera Z) and the ground (x, y) for every pixel."""
    u, v = np.meshgrid(np.arange(cam.width, dtype=np.float64), np.arange(cam.height, dtype=np.float64))
    pixels = np.stack((u, v, np.ones_like(u)), axis=-1)
    rays = pixels @ np.linalg.inv(cam.K).T
    world = rays @ cam.R
    origin = cam.center()
    dz = world[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        z = -origin[2] / dz
    hit = (dz < 0) & (z > 0)
    z = np.where(hit, z, np.inf)
    with np.errstate(invalid="ignore"):
        x = origin[0] + z * world[..., 0]
        y = origin[1] + z * world[..., 1]
    return z, x, y


def court_plane_depth(cam) -> np.ndarray:
    """Return the camera-frame Z of each pixel ray's intersection with the ground (z = 0), inf if none."""
    return _ground_rays(cam)[0]


def court_mask(cam, margin=0.5) -> np.ndarray:
    """Return pixels whose ground point is inside the doubles court shrunk by margin metres.

    Points within 1.5 m of the net line (y = 0) in y are excluded, so players and net are mostly out.
    """
    z, x, y = _ground_rays(cam)
    finite = np.isfinite(z)
    with np.errstate(invalid="ignore"):
        return (
            finite
            & (np.abs(x) <= DOUBLES_HALF_WIDTH - margin)
            & (np.abs(y) <= HALF_LENGTH - margin)
            & (np.abs(y) >= 1.5)
        )


def align_scale_shift(pred, target, mask):
    """Least-squares (s, b) with s * pred + b ~ target over the mask's finite pixels.

    Robust by two passes: the second drops pixels whose residual exceeds 3x the first pass's
    median absolute residual. Returns (nan, nan) if fewer than two pixels are usable.
    """
    pred, target = np.asarray(pred, dtype=np.float64), np.asarray(target, dtype=np.float64)
    use = np.asarray(mask, dtype=bool) & np.isfinite(pred) & np.isfinite(target)
    x, y = pred[use], target[use]
    if x.size < 2:
        return float("nan"), float("nan")

    def fit(x, y):
        design = np.column_stack((x, np.ones_like(x)))
        solution = np.linalg.lstsq(design, y, rcond=None)[0]
        return float(solution[0]), float(solution[1])

    def refine(s, b, passes):
        for _ in range(passes):
            residual = np.abs(s * x + b - y)
            keep = residual <= 3 * np.median(residual)
            if keep.sum() < 2:
                break
            s, b = fit(x[keep], y[keep])
        return s, b

    def score(s, b):
        return float(np.median(np.abs(s * x + b - y)))

    # Candidate 1: plain least squares, then the two-pass trimming (iterated a few more times).
    # Candidate 2 starts from a median-of-pair-slopes seed so heavy outlier contamination
    # cannot ruin the first pass. The candidate with the smaller median residual wins.
    best = refine(*fit(x, y), 6)
    rng = np.random.default_rng(0)
    m = min(x.size, 4000)
    i, j = rng.integers(0, x.size, m), rng.integers(0, x.size, m)
    ok = np.abs(x[i] - x[j]) > 1e-9
    if ok.any():
        s2 = float(np.median((y[i] - y[j])[ok] / (x[i] - x[j])[ok]))
        b2 = float(np.median(y - s2 * x))
        cand = refine(s2, b2, 6)
        if score(*cand) < score(*best):
            best = cand
    return best


def ball_radius_px(cam, xyz_est_or_gt) -> np.ndarray:
    """Return the ball's image radius in pixels, f * BALL_RADIUS / Zc, for positions in metres.

    The evaluation passes the TRUE ball position here, only to choose the read-out window size.
    """
    xyz = np.asarray(xyz_est_or_gt, dtype=np.float64).reshape(-1, 3)
    z = xyz @ cam.R[2] + cam.t[2]
    with np.errstate(divide="ignore", invalid="ignore"):
        radius = cam.K[0, 0] * BALL_RADIUS / z
    return np.where(z > 0, radius, np.nan)


def method_a(frames_depth, uv, cam, radius_px, mode="median", align=False, precomputed=None) -> np.ndarray:
    """Place the ball at the predicted depth along its observed pixel ray; returns (N, 3) metres.

    frames_depth is a callable i -> (H, W) predicted camera-Z depth, or an indexable/iterable of
    such maps. With align=True (method A+) each frame's map is first rescaled with
    align_scale_shift against court_plane_depth(cam) on court_mask(cam). Frames without a finite uv
    (or whose depth cannot be read) are NaN. precomputed=(plane, mask) skips recomputing them.
    """
    uv = np.asarray(uv, dtype=np.float64).reshape(-1, 2)
    radius_px = np.broadcast_to(np.asarray(radius_px, dtype=np.float64), (len(uv),))
    if not callable(frames_depth):
        maps = frames_depth if hasattr(frames_depth, "__getitem__") else list(frames_depth)
        frames_depth = maps.__getitem__
    plane = mask = None
    if align:
        plane, mask = precomputed if precomputed is not None else (court_plane_depth(cam), court_mask(cam))
    z = np.full(len(uv), np.nan)
    for i in range(len(uv)):
        if not np.isfinite(uv[i]).all():
            continue
        depth = np.asarray(frames_depth(i))
        if align:
            s, b = align_scale_shift(depth, plane, mask)
            if not (np.isfinite(s) and np.isfinite(b)):
                continue
            depth = s * depth.astype(np.float64) + b
        z[i] = ball_depth(depth, uv[i], radius_px[i], mode)
    return backproject(cam, uv, z)
