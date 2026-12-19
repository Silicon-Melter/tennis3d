"""Classical court, ball, and impact observations for a fixed RGB camera."""

from collections import deque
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


def _refine_lines(initial, white, gray):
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
    # Sample luma across the stripe. The binary ridge supplies correspondences,
    # while the intensity profile also uses partially covered pixels.
    half_width = 2 if size < 1000 else 3
    offsets_px = np.arange(-half_width, half_width + 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    response = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel).astype(float)
    directions = segments[:, 1] - segments[:, 0]
    axes = np.eye(2, dtype=int)[np.argmax(abs(directions[:, ::-1]), axis=1)]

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
        matched, lines = pixels[indices[found]], line_index[found]
        axis = axes[lines]
        neighbors = matched[:, None, :] + offsets_px[None, :, None] * axis[:, None, :]
        cols = np.clip(neighbors[..., 0], 0, white.shape[1] - 1)
        rows = np.clip(neighbors[..., 1], 0, white.shape[0] - 1)
        profile = response[rows, cols]
        weights = np.maximum(profile - 0.15 * profile[:, half_width:half_width + 1], 0)
        correction = (weights @ offsets_px) / np.maximum(weights.sum(axis=1), 1)
        return matched + np.clip(correction, -1, 1)[:, None] * axis, lines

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
    white = ((gray >= 125) & (hsv[..., 1] <= 125)).astype(np.uint8)
    court, rms = _refine_lines(initial, white, gray)
    net = None
    if rough_net_kp is not None:
        tape = (gray >= 125) & (hsv[..., 1] <= 115)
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


def _blend_evidence(frame, background, target, foreground):
    """Measure colour and luminance changes consistent with a partially covered pixel."""
    rows, columns = np.nonzero(foreground)
    old = background[rows, columns].astype(np.float32)
    delta = frame[rows, columns] - old
    toward = target - old

    # Luma and chroma can be attenuated independently in subsampled video.
    chroma = toward[:, 1:]
    norm = np.maximum(np.hypot(*chroma.T), 1)
    along = np.sum(delta[:, 1:] * chroma, axis=1) / norm
    across = np.abs(delta[:, 1] * chroma[:, 1] - delta[:, 2] * chroma[:, 0]) / norm
    light = np.sign(toward[:, 0]) * delta[:, 0]
    strong = ((along >= 1) & (across <= 0.22 * along + 1.1)
              & (light >= np.maximum(1, 0.18 * along))
              & (along <= norm * 1.15 + 2))
    return rows, columns, along, across, light, strong


def _frame_context(frames, radius):
    """Yield each (H, W, 3) RGB frame with neighbours up to radius frames away."""
    window = deque()
    for frame in frames:
        window.append(frame.copy() if radius else frame)
        if len(window) > radius:
            if len(window) > 2 * radius + 1:
                window.popleft()
            yield window[-radius - 1], window[0], window[-1]
    for remaining in range(min(radius, len(window)), 0, -1):
        yield window[-remaining], window[max(0, len(window) - remaining - radius)], window[-1]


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
    chroma_background = cv2.cvtColor(background, cv2.COLOR_RGB2YCrCb)
    target = cv2.cvtColor(np.uint8([[ball_rgb]]), cv2.COLOR_RGB2YCrCb)[0, 0]
    # At small image sizes a ball can be smaller than a codec chroma sample.
    # Use local luma contrast as supporting evidence when chroma is compatible
    # with a heavily attenuated blend. Motion and area still constrain the pick.
    allow_weak_chroma = scale <= 0.85
    contrast_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    positive = target[0] > chroma_background[..., 0]
    history = []
    track_start = 0
    points, confidence = [], []
    context_radius = 3
    for i, (frame, past, future) in enumerate(_frame_context(frames, context_radius)):
        hsv = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)
        mask = cv2.inRange(hsv, (low_hue, low_sat, low_value), (high_hue, 255, 255))
        if hue < hue_radius:
            mask |= cv2.inRange(hsv, (180 + hue - hue_radius, low_sat, low_value), (179, 255, 255))
        if hue + hue_radius >= 180:
            mask |= cv2.inRange(hsv, (0, low_sat, low_value), (hue + hue_radius - 180, 255, 255))
        colors = cv2.cvtColor(frame, cv2.COLOR_RGB2YCrCb)
        difference = cv2.absdiff(colors, chroma_background)
        foreground = cv2.inRange(difference, (0, 0, 0), (1, 1, 1)) == 0
        mask[cv2.inRange(difference, (0, 0, 0), (12, 12, 12)) != 0] = 0
        evidence = np.zeros(mask.shape, dtype=np.float32)
        direct = mask != 0
        direct_hue = np.abs(hsv[..., 0][direct].astype(float) - hue)
        direct_hue = np.minimum(direct_hue, 180 - direct_hue) / hue_radius
        direct_sat = (hsv[..., 1][direct].astype(float) - saturation) / 255
        evidence[direct] = 0.65 + 0.35 * np.exp(-direct_hue**2 - direct_sat**2)
        rows, columns, along, across, light, strong = _blend_evidence(
            colors, chroma_background, target, foreground,
        )
        evidence[rows[strong], columns[strong]] = np.maximum(
            evidence[rows[strong], columns[strong]], 0.18 + 0.62 * np.clip(along[strong] / 32, 0, 1),
        )
        if allow_weak_chroma:
            compatible = (along >= -3) & (across <= 4 + 0.20 * np.maximum(along, 0))
            compatible &= light >= 2
            rr, cc = rows[compatible], columns[compatible]
            response = cv2.absdiff(colors[..., 0], chroma_background[..., 0])
            contrast = cv2.morphologyEx(response, cv2.MORPH_TOPHAT, contrast_kernel)
            supported = contrast[rr, cc] >= 3
            rr, cc = rr[supported], cc[supported]
            evidence[rr, cc] = np.maximum(evidence[rr, cc], 0.20)
        gray = colors[..., 0]
        past_gray = cv2.cvtColor(past, cv2.COLOR_RGB2GRAY)
        future_gray = cv2.cvtColor(future, cv2.COLOR_RGB2GRAY)
        recent = np.where(positive, cv2.subtract(gray, past_gray), cv2.subtract(past_gray, gray))
        upcoming = np.where(positive, cv2.subtract(gray, future_gray), cv2.subtract(future_gray, gray))
        edge_frame = frame is past or frame is future
        novelty = cv2.max(recent, upcoming) if edge_frame else cv2.min(recent, upcoming)
        mask[evidence > 0] = 255
        count, labels, stats, centers = cv2.connectedComponentsWithStats(mask, connectivity=8)
        candidates = np.flatnonzero((stats[1:count, cv2.CC_STAT_AREA] >= min_area)
                                    & (stats[1:count, cv2.CC_STAT_AREA] <= max_area)) + 1
        scores = []
        for candidate in candidates:
            x, y, w, h, _ = stats[candidate]
            region = np.s_[y:y + h, x:x + w]
            component = labels[region] == candidate
            weights = evidence[region][component]
            local_y = difference[region][..., 0][component].astype(float)
            yy, xx = np.nonzero(component)
            # Chroma has already selected the support. Luminance retains full
            # spatial resolution in video with subsampled chroma.
            centers[candidate] = np.average(np.column_stack((xx + x, yy + y)), axis=0,
                                            weights=weights * (1 + local_y**2))
            score = weights.max()
            if score < 0.75:
                motion = novelty[region][component]
                peak = np.max(np.minimum(local_y, motion + 2))
                if peak < 4 and score < 0.3:
                    score = 0
                else:
                    # Suppress persistent colour shifts and reward local contrast
                    # that moves independently of the background.
                    score = max(0.12 * score, score * 0.5 * min(1, peak / 12)
                                + 0.45 * min(1, (peak / 30)**1.4))
            scores.append(score)
        scores = np.asarray(scores)
        candidates, scores = candidates[scores > 0], scores[scores > 0]
        if history and i - history[-1][0] > 3:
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
            # Very weak blends must lie close to the prediction. Allow
            # stronger observations to establish a change in direction.
            nearby &= ((scores >= 0.26) | ((scores >= 0.12) & (distances <= 0.55 * gate))
                       | ((scores >= 0.08) & (distances <= 0.25 * gate)))
            # A weak opening pick can lock onto a moving player edge. During
            # acquisition, give a much stronger candidate a chance to restart.
            nearby_best = scores[nearby].max(initial=0)
            if len(candidates) and i - track_start <= 3:
                strongest = int(np.argmax(scores))
                minimum = max(0.52, 1.9 * nearby_best, max(confidence[track_start:i]) + 0.1)
                if not nearby[strongest] and scores[strongest] >= minimum:
                    for j in range(track_start, i):
                        points[j], confidence[j] = (np.nan, np.nan), 0.0
                    history.clear()
            if history:
                candidates, distances, scores = candidates[nearby], distances[nearby], scores[nearby]
        else:
            reliable = scores >= 0.24
            candidates, scores = candidates[reliable], scores[reliable]
        if not len(candidates):
            points.append((np.nan, np.nan))
            confidence.append(0.0)
            continue

        if history:
            clear_color = scores >= 0.75
            if clear_color.any():
                best = np.argmin(np.where(clear_color, distances, np.inf))
            else:
                # Resolve ambiguous luma peaks using both colour and motion.
                best = np.argmin(distances / np.sqrt(elapsed) - 10 * np.log(scores))
        else:
            best = np.argmax(scores)
            track_start = i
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
    hop = max(1, round(rate * 0.001))
    power = high**2
    starts = np.arange(0, len(power), hop)
    block_power = np.add.reduceat(power, starts) / np.minimum(hop, len(power) - starts)
    energy = gaussian_filter1d(block_power, 2.5, truncate=3, mode="constant")
    floor = max(float(np.median(energy)), float(energy.max()) * 1e-8, np.finfo(float).tiny)
    above_floor = 10 * (np.log10(np.maximum(energy, np.finfo(float).tiny)) - np.log10(floor))
    peaks, _ = find_peaks(np.r_[-np.inf, above_floor, -np.inf],
                          height=np.nextafter(float(top_db), np.inf))
    peaks -= 1
    # Timestamp the rising edge rather than the centre of a burst. At a hit,
    # a few milliseconds can change which shot a video frame belongs to.
    radius = max(1, round(0.030 * rate / hop))
    minimum_gap = max(1, int(np.ceil(min_gap_s * rate / hop)))
    onsets = []
    for peak in peaks[np.argsort(energy[peaks])[::-1]]:
        start = max(0, peak - radius)
        local = block_power[start:min(len(block_power), peak + 5)]
        threshold = max(floor, 0.1 * np.max(local))
        active = np.flatnonzero(local > threshold)
        if active.size == 0:
            continue
        last = np.argmax(local)
        before = active[active <= last]
        breaks = np.flatnonzero(np.diff(before) > 2)
        onset = start + before[breaks[-1] + 1 if breaks.size else 0]
        if all(abs(onset - earlier) >= minimum_gap for earlier in onsets):
            onsets.append(onset)
    return np.asarray(sorted(onsets), dtype=float) * (hop / rate)
