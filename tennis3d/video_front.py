"""Classical court, ball, and impact observations for a fixed RGB camera."""

from collections.abc import Sequence
from tempfile import TemporaryFile

import cv2
import numpy as np
from scipy.io import wavfile
from scipy.ndimage import gaussian_filter1d, maximum_filter
from scipy.optimize import least_squares
from scipy.signal import butter, find_peaks, sosfilt, sosfilt_zi
from scipy.spatial import cKDTree

from .court import COURT_KEYPOINTS_3D


_LINE_ENDPOINTS = ((0, 1), (2, 3), (0, 2), (1, 3), (4, 6), (5, 7),
                   (8, 9), (10, 11), (12, 13))
_BACKGROUND_SAMPLES = 15


def _refine_lines(initial, white):
    """Align projected court lines using bright stripe centres, in pixels."""
    size = max(white.shape)
    center = np.array(white.shape[::-1]) / 2
    radius = max(12.0, size * 0.015)
    segments = initial[np.array(_LINE_ENDPOINTS)]
    region = np.zeros_like(white)
    for line in segments:
        a, b = np.rint(line).astype(int)
        cv2.line(region, tuple(a), tuple(b), 1, int(2 * radius + 1))
    distance = cv2.distanceTransform(white, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    ridge = (distance > 0) & (distance == maximum_filter(distance, size=3)) & (region != 0)
    pixels = np.column_stack(np.nonzero(ridge)[::-1])
    if not len(pixels):
        return initial, np.nan
    tree = cKDTree(pixels)

    samples = []
    line_index = []
    for i, (a, b) in enumerate(segments):
        n = max(8, int(np.linalg.norm(b - a) / 3))
        mix = np.linspace(0.02, 0.98, n)[:, None]
        samples.append(a + mix * (b - a))
        line_index.extend([i] * n)
    samples = (np.concatenate(samples) - center) / size
    line_index = np.array(line_index)
    keypoints = (initial - center) / size
    state = np.eye(3).ravel()[:8]

    def project(points, parameters):
        matrix = np.r_[parameters, 1.0].reshape(3, 3)
        return cv2.perspectiveTransform(points[None], matrix)[0] * size + center

    def correspond(parameters):
        distances, indices = tree.query(project(samples, parameters), distance_upper_bound=radius)
        found = np.isfinite(distances)
        return pixels[indices[found]], line_index[found]

    def offsets(parameters, matched, lines):
        ends = project(keypoints, parameters)[np.array(_LINE_ENDPOINTS)[lines]]
        a, b = ends[:, 0], ends[:, 1]
        dx, dy = (b - a).T
        normals = np.column_stack((-dy, dx)) / np.maximum(np.hypot(dx, dy)[:, None], 1e-9)
        return np.sum((matched - a) * normals, axis=1)

    for _ in range(20):
        matched, lines = correspond(state)
        if len(np.unique(lines)) < 4:
            break

        def residual(parameters):
            # Keep weakly observed parts of the court near the starting homography.
            prior = 0.25 * (project(keypoints, parameters) - initial).ravel()
            return np.r_[offsets(parameters, matched, lines), prior]

        fitted = least_squares(residual, state, loss="soft_l1", f_scale=1.5, max_nfev=12).x
        movement = project(keypoints, fitted) - project(keypoints, state)
        state = fitted
        if np.max(np.abs(movement)) < 0.02:
            break

    matched, lines = correspond(state)
    errors = offsets(state, matched, lines)
    # Report the stripe pixels supporting the model, dropping clutter and occlusions.
    inliers = np.abs(errors) <= max(2.0, size * 0.0025)
    rms = np.sqrt(np.mean(errors[inliers] ** 2)) if inliers.any() else np.nan
    return project(keypoints, state), float(rms)


def _snap_net(white, rough):
    """Snap (3, 2) net landmarks to tape top rows within 20 pixels."""
    snapped = np.asarray(rough, dtype=float).copy()
    top_edge = white.astype(bool)
    top_edge[1:] &= white[:-1] == 0
    height, width = white.shape
    half_width = max(13, width // 100)
    for point in snapped:
        x, y = point
        if not np.isfinite(point).all():
            continue
        column = round(x)
        left, right = max(0, column - half_width), min(width, column + half_width + 1)
        top = max(0, int(np.ceil(y - 20)))
        bottom = min(height, int(np.floor(y + 20)) + 1)
        if left >= right or top >= bottom:
            continue
        support = top_edge[top:bottom, left:right].sum(axis=1)
        rows = np.flatnonzero(support >= max(3, support.max() * 0.5)) + top
        if len(rows):
            point[1] = rows[np.argmin(abs(rows - y))]
    return snapped


def refine_keypoints(frame_rgb, rough_court_kp, rough_net_kp=None):
    """Refine landmarks in pixels on an (H, W, 3) uint8 RGB image.

    Return court (14, 2), optional net (3, 2), and a dict with line_rms_px.
    The RMS is NaN when no supporting court stripes are found.
    """
    xy = COURT_KEYPOINTS_3D[:, :2]
    rough = np.asarray(rough_court_kp, dtype=float)
    valid = np.isfinite(rough).all(axis=1)
    if valid.sum() < 4:
        raise ValueError("At least four finite court keypoints are required")
    homography, _ = cv2.findHomography(xy[valid], rough[valid])
    if homography is None:
        raise ValueError("Court keypoints do not determine a homography")
    initial = cv2.perspectiveTransform(xy[None], homography)[0]
    hsv = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
    # Keep anti-aliased stripes visible when a line spans less than one pixel.
    gray_min, sat_max = (125, 125) if max(gray.shape) < 800 else (165, 85)
    white = ((gray >= gray_min) & (hsv[..., 1] <= sat_max)).astype(np.uint8)
    court, rms = _refine_lines(initial, white)
    net = None
    if rough_net_kp is not None:
        tape = (gray >= min(145, gray_min)) & (hsv[..., 1] <= max(105, sat_max))
        net = _snap_net(tape, rough_net_kp)
    return court, net, {"line_rms_px": rms}


def _median(samples):
    """Return the median (H, W, 3) uint8 RGB frame, or None for no samples."""
    if not len(samples):
        return None
    stack = np.stack(samples)
    background = np.empty_like(stack[0])
    for start in range(0, background.shape[0], 64):
        rows = slice(start, start + 64)
        background[rows] = np.median(stack[:, rows], axis=0, overwrite_input=True)
    return background


def _sample_background(frames):
    """Estimate a uint8 RGB background from a bounded sample of a frame stream."""
    rng = np.random.default_rng(0)
    samples = []
    for i, frame in enumerate(frames):
        if i < _BACKGROUND_SAMPLES:
            samples.append(frame.copy())
        else:
            index = rng.integers(i + 1)
            if index < _BACKGROUND_SAMPLES:
                samples[index] = frame.copy()
    return _median(samples)


def _blend_mask(frame, background, ball_rgb, foreground):
    """Find foreground pixels whose chroma moved from the background toward the ball."""
    rows, columns = np.nonzero(foreground)
    old = background[rows, columns].astype(np.float32)
    delta = frame[rows, columns] - old
    target = np.asarray(ball_rgb, dtype=np.float32) - old

    def opponent(colors):
        r, g, b = colors.T
        return r - g, (r + g) * 0.5 - b

    du, dv = opponent(delta)
    tu, tv = opponent(target)
    norm = np.maximum(np.hypot(tu, tv), 1)
    along = (du * tu + dv * tv) / norm
    across = np.abs(du * tv - dv * tu) / norm
    luma = delta @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    mixed = ((along >= np.maximum(8, 0.035 * norm)) & (along <= norm * 1.1)
             & (across <= along * 0.18 + 2) & (luma >= 12))
    return rows[mixed], columns[mixed]


def _track(frames, background, ball_rgb, min_area, max_area):
    """Return (N, 2) ball pixels and (N,) confidences for RGB frames."""
    hue, saturation, value = map(int, cv2.cvtColor(
        np.uint8([[ball_rgb]]), cv2.COLOR_RGB2HSV,
    )[0, 0])
    hue_radius = 13
    low_hue = max(0, hue - hue_radius)
    high_hue = min(179, hue + hue_radius)
    low_sat = max(35, int(0.38 * saturation))
    low_value = max(55, int(0.36 * value))
    scale = max(background.shape[:2]) / 1280
    history = []
    points, confidence = [], []
    for i, frame in enumerate(frames):
        hsv = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)
        mask = cv2.inRange(hsv, (low_hue, low_sat, low_value), (high_hue, 255, 255))
        if hue < hue_radius:
            mask |= cv2.inRange(hsv, (180 + hue - hue_radius, low_sat, low_value), (179, 255, 255))
        if hue + hue_radius >= 180:
            mask |= cv2.inRange(hsv, (0, low_sat, low_value), (hue + hue_radius - 180, 255, 255))
        difference = cv2.absdiff(frame, background)
        foreground = cv2.inRange(difference, (0, 0, 0), (16, 16, 16)) ^ 255
        mask &= foreground
        # Motion blur and 4:2:0 video can blend a small yellow ball into blue.
        rows, columns = _blend_mask(frame, background, ball_rgb, foreground)
        mask[rows, columns] = 255
        count, labels, stats, centers = cv2.connectedComponentsWithStats(mask, connectivity=8)
        candidates = np.flatnonzero((stats[1:count, cv2.CC_STAT_AREA] >= min_area)
                                    & (stats[1:count, cv2.CC_STAT_AREA] <= max_area)) + 1
        if history and i - history[-1][0] > 5:
            history.clear()
        if history:
            last, position = history[-1]
            velocity = np.zeros(2)
            if len(history) == 2:
                older, previous = history[0]
                velocity = (position - previous) / (last - older)
            elapsed = i - last
            prediction = position + elapsed * velocity
            distances = np.linalg.norm(centers[candidates] - prediction, axis=1)
            gate = max(12.0, 32 * scale) + elapsed * (10 * scale + 0.65 * np.linalg.norm(velocity))
            nearby = distances <= gate
            candidates, distances = candidates[nearby], distances[nearby]
        if not len(candidates):
            points.append((np.nan, np.nan))
            confidence.append(0.0)
            continue

        scores = []
        for candidate in candidates:
            x, y, w, h, _ = stats[candidate]
            region = np.s_[y:y+h, x:x+w]
            colors = hsv[region][labels[region] == candidate].astype(float)
            delta = np.abs(colors[:, 0] - hue)
            chroma = np.minimum(np.minimum(delta, 180 - delta) / hue_radius, 1.6)
            sat_error = np.abs(colors[:, 1] - saturation) / 255
            scores.append(float(0.25 + 0.75 * np.exp(-np.mean(chroma**2 + sat_error**2))))
        best = np.argmin(distances) if history else np.argmax(scores)
        point = centers[candidates[best]]
        points.append(point)
        confidence.append(scores[best])
        history = history[-1:] + [(i, point)]
    return np.asarray(points, dtype=float).reshape(-1, 2), np.asarray(confidence, dtype=float)


def detect_ball(frames, *, ball_rgb=(205, 220, 60), min_area=2, max_area=400, background=None):
    """Track an optic-yellow ball in iterable (H, W, 3) uint8 RGB frames.

    A supplied background has the same shape and dtype. Component area bounds
    are in pixels. Return (N, 2) floating (u, v) pixels and (N,) confidence
    in [0, 1], with NaN coordinates and zero confidence for missing picks.
    """
    if not 1 <= min_area <= max_area:
        raise ValueError("Expected 1 <= min_area <= max_area")
    if background is not None:
        return _track(frames, background, ball_rgb, min_area, max_area)
    if isinstance(frames, (Sequence, np.ndarray)):
        if len(frames):
            indices = np.linspace(0, len(frames) - 1, min(len(frames), _BACKGROUND_SAMPLES), dtype=int)
            background = _median([frames[i] for i in indices])
            return _track(frames, background, ball_rgb, min_area, max_area)
    else:
        # Replay a one-shot iterable after estimating its sampled median.
        with TemporaryFile() as spool:
            def record():
                for frame in frames:
                    np.save(spool, frame, allow_pickle=False)
                    yield frame

            background = _sample_background(record())
            end = spool.tell()
            spool.seek(0)

            def replay():
                while spool.tell() < end:
                    yield np.load(spool, allow_pickle=False)

            if background is not None:
                return _track(replay(), background, ball_rgb, min_area, max_area)
    return np.empty((0, 2)), np.empty(0)


def audio_hits(wav_path, *, min_gap_s=0.35, top_db=12):
    """Return sorted (K,) onset times in seconds from a mono WAV.

    Peaks in high-frequency energy must exceed the median floor by top_db
    decibels and be separated by at least min_gap_s seconds.
    """
    rate, audio = wavfile.read(wav_path)
    if audio.ndim != 1:
        raise ValueError("Expected a mono WAV file")
    if not np.isfinite([min_gap_s, top_db]).all() or min_gap_s < 0:
        raise ValueError("Expected a non-negative minimum gap and finite thresholds")
    if not len(audio):
        return np.empty(0)
    signal = audio.astype(float)
    if audio.dtype == np.uint8:
        signal -= 128
    sos = butter(4, min(1200.0, rate * 0.2), btype="highpass", fs=rate, output="sos")
    high = sosfilt(sos, signal, zi=sosfilt_zi(sos) * signal[0])[0]
    hop = max(1, round(rate * 0.0025))
    energy = gaussian_filter1d(high**2, max(1, rate * 0.0025), truncate=3, mode="constant")[::hop]
    floor = max(float(np.median(energy)), float(energy.max()) * 1e-8, np.finfo(float).tiny)
    above_floor = 10 * (np.log10(np.maximum(energy, np.finfo(float).tiny)) - np.log10(floor))
    peaks, _ = find_peaks(np.r_[-np.inf, above_floor, -np.inf],
                          height=np.nextafter(float(top_db), np.inf),
                          distance=max(1, np.ceil(min_gap_s * rate / hop)))
    return (peaks - 1) * (hop / rate)
