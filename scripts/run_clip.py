"""Reconstruct a tennis rally from a fixed-camera MP4 and a mono WAV."""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d

from tennis3d import calib, hybrid, lift, physics_fit, video_front
from tennis3d.court import (
    DOUBLES_HALF_WIDTH, HALF_LENGTH, NET_HEIGHT_CENTER, NET_TOP_POINTS_3D, SERVICE_LINE_Y,
    SINGLES_HALF_WIDTH, is_in,
)


_COLORS = {"B": (250, 165, 70), "C": (215, 105, 240), "H": (45, 215, 250)}
_IN = (80, 230, 95)
_OUT = (80, 90, 255)
_LABEL = (230, 232, 235)


def _frame_range(value):
    """Parse a half-open interval of zero-based source frame indices."""
    try:
        begin, end = value.split(":")
        begin, end = int(begin or 0), int(end) if end else None
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected start:stop frame indices") from error
    if begin < 0 or (end is not None and end <= begin):
        raise argparse.ArgumentTypeError("expected 0 <= start < stop")
    return begin, end


def _manual_hits(value):
    """Parse comma-separated source timestamps in seconds."""
    try:
        hits = np.asarray([float(part) for part in value.split(",")] if value else [])
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected comma-separated hit times in seconds") from error
    if not np.isfinite(hits).all() or np.any(hits < 0):
        raise argparse.ArgumentTypeError("hit times must be finite and non-negative")
    return np.unique(hits)


def _video_frames(path, interval, stage, *, rgb=True):
    """Yield selected (H, W, 3) uint8 frames and report progress."""
    capture = cv2.VideoCapture(str(path))
    begin, end = interval
    try:
        if not capture.isOpened():
            raise OSError(f"Could not open video {path}")
        for _ in range(begin):
            if not capture.grab():
                return
        index = begin
        while end is None or index < end:
            ok, frame = capture.read()
            if not ok:
                break
            index += 1
            if (index - begin) % 100 == 0:
                print(f"{stage} {index - begin} frames", flush=True)
            yield cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) if rgb else frame
    finally:
        capture.release()


def _json_array(values):
    """Convert numeric arrays to lists with JSON null for non-finite entries."""
    values = np.asarray(values)
    return np.where(np.isfinite(values), values, None).tolist()


def _margin(xy, receiving_side):
    """Return the ball centre's signed distance to the receiving singles lines in metres."""
    x, y = xy
    distances = np.array([SINGLES_HALF_WIDTH - abs(x), y * receiving_side,
                          HALF_LENGTH - y * receiving_side])
    if np.min(distances) >= 0:
        return float(np.min(distances))
    return -float(np.linalg.norm(np.minimum(distances, 0)))


def _fit_report(fit, offset_s=0):
    """Report per-shot contact positions in metres and reprojection RMS in pixels."""
    shots = []
    valid_shots = [shot for shot in fit.shots if np.isfinite(shot.t_hit)]
    contacts = fit._contacts or [(shot.bounce_time, shot.bounce_xyz) for shot in valid_shots
                                  if np.isfinite(shot.bounce_time)]
    for shot in fit.shots:
        shots.append({
            "t_hit": float(shot.t_hit + offset_s) if np.isfinite(shot.t_hit) else None,
            "rms_px": float(shot.rms_px) if np.isfinite(shot.rms_px) else None,
            "n_obs": int(shot.n_obs),
            "bounce_xyz": _json_array(shot.bounce_xyz) if np.isfinite(shot.bounce_time) else None,
        })
    bounces = []
    if valid_shots:
        starts = [shot.t_hit for shot in valid_shots]
        for time, position in sorted(contacts, key=lambda contact: contact[0]):
            index = max(0, np.searchsorted(starts, time, side="right") - 1)
            shot = valid_shots[index]
            side = int(np.sign(shot.vel0[1]) or -np.sign(shot.pos0[1]) or np.sign(position[1]) or 1)
            bounces.append({
                "xyz": _json_array(position),
                "receiving_side": side,
                "is_in": is_in(position[:2], side),
                "line_margin_m": _margin(position[:2], side),
            })
    return {"shots": shots, "bounces": bounces}


def _play_roi(camera):
    """Return an (H, W) mask of forward rays intersecting the play box in metres."""
    low = (-DOUBLES_HALF_WIDTH - 4, -HALF_LENGTH - 7, 0)
    high = (4, HALF_LENGTH + 7, 8)
    origin = camera.center()
    pixel_to_world = np.linalg.solve(camera.K.T, camera.R)
    columns = np.arange(camera.width)[None, :]
    roi = np.empty((camera.height, camera.width), dtype=bool)
    for start in range(0, camera.height, 64):
        rows = np.arange(start, min(start + 64, camera.height))[:, None]
        enter = np.zeros((len(rows), camera.width))
        leave = np.full_like(enter, np.inf)
        for axis, (lower, upper) in enumerate(zip(low, high)):
            direction = (columns * pixel_to_world[0, axis] + rows * pixel_to_world[1, axis]
                         + pixel_to_world[2, axis])
            parallel = np.abs(direction) < 1e-12
            divisor = np.where(parallel, 1, direction)
            near, far = (lower - origin[axis]) / divisor, (upper - origin[axis]) / divisor
            enter = np.maximum(enter, np.where(parallel, 0, np.minimum(near, far)))
            parallel_limit = np.inf if lower <= origin[axis] <= upper else -np.inf
            leave = np.minimum(leave, np.where(parallel, parallel_limit, np.maximum(near, far)))
        roi[start:start + len(rows)] = (leave >= enter) & (leave > 0)
    return roi


def _spans(mask):
    """Yield half-open frame intervals spanning consecutive true values."""
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def _moving_segments(uv, conf, fps, image_width):
    """Find half-open play intervals from (N, 2) pixel detections at fps Hz."""
    seen = np.flatnonzero(np.isfinite(uv).all(axis=1) & (conf > 0))
    if len(seen) < 4:
        return np.empty((0, 2), dtype=int)
    max_gap = max(2, round(0.18 * fps))
    gaps = np.diff(seen)
    speed = np.linalg.norm(np.diff(uv[seen], axis=0), axis=1) * fps / gaps
    neighbor_speed = np.maximum(np.r_[0, speed[:-1]], np.r_[speed[1:], 0])
    # Do not interpolate a switch between isolated detections on distinct tracks.
    jumps = (speed > 0.45 * image_width) & (speed > 3 * neighbor_speed)
    breaks = np.flatnonzero((gaps > max_gap) | jumps) + 1
    segments = []
    window = max(3, round(0.13 * fps))
    for indices in np.split(seen, breaks):
        if len(indices) < 4:
            continue
        frames = np.arange(indices[0], indices[-1] + 1)
        track = np.column_stack([np.interp(frames, indices, uv[indices, axis]) for axis in (0, 1)])
        track = gaussian_filter1d(track, 0.8, axis=0, mode="nearest")
        movement = np.linalg.norm(track[window:] - track[:-window], axis=1)
        moving = np.zeros(len(frames), dtype=bool)
        for start in np.flatnonzero(movement >= max(2.5, image_width / 640)):
            moving[start:start + window + 1] = True
        segments.extend(_spans(moving) + frames[0])
    return np.asarray(segments, dtype=int).reshape(-1, 2)


def _track_hits(uv, conf, segments, fps, audio):
    """Return track-reversal times in seconds with optional nearby audio alignment."""
    candidates = []
    for begin, end in segments:
        frames = np.arange(begin, end)
        seen = frames[conf[frames] > 0]
        if len(seen) < 9:
            continue
        v = gaussian_filter1d(np.interp(frames, seen, uv[seen, 1]), 1, mode="nearest")
        velocity = np.diff(v)
        direction = np.where(np.abs(velocity) >= 0.25, np.sign(velocity), 0)
        # Each direction must persist for at least four frame intervals.
        edges = np.r_[0, np.flatnonzero(np.diff(direction)) + 1, len(direction)]
        runs = [(a, b) for a, b in zip(edges[:-1], edges[1:])
                if b - a >= 4 and direction[a] != 0]
        for (a, b), (c, _) in zip(runs, runs[1:]):
            if direction[a] == direction[c] or c - b > max(3, round(0.15 * fps)):
                continue
            # Use the extremum of the smoothed track between the two runs.
            turn = b + np.argmax(direction[a] * v[b:c + 1])
            time = (begin + turn) / fps
            strength = min(abs(v[b] - v[b - 4]), abs(v[c + 4] - v[c]))
            candidates.append((time, strength, begin / fps, end / fps))
    selected = []
    for candidate in sorted(candidates, key=lambda item: -item[1]):
        if all(abs(candidate[0] - previous[0]) >= 0.6 - 1e-9 for previous in selected):
            selected.append(candidate)
    selected.sort()
    hits, sources = [], []
    for i, (time, _, begin, end) in enumerate(selected):
        nearby = audio[(np.abs(audio - time) <= 0.080 + 1e-9) & (audio >= begin) & (audio < end)]
        next_time = selected[i + 1][0] if i + 1 < len(selected) else np.inf
        nearby = nearby[nearby <= next_time - 0.6 + 1e-9]
        if hits:
            nearby = nearby[nearby >= hits[-1] + 0.6 - 1e-9]
        if nearby.size:
            hits.append(float(nearby[np.argmin(np.abs(nearby - time))]))
            sources.append("track reversal + audio")
        else:
            hits.append(time)
            sources.append("track reversal")
    return np.asarray(hits), sources


def _reconstruct_segments(uv, conf, segments, hit_times, camera, court, lift_net, fps, model):
    """Run B, C and H on moving intervals and report clip-relative results."""
    paths = {method: np.full((len(uv), 3), np.nan) for method in _COLORS}
    reports = {method: {"seconds": 0.0} for method in paths}
    for method in ("B", "H"):
        reports[method].update(shots=[], bounces=[])
    before = physics_fit.FIT_STATS.copy()
    previous_end = 0
    for begin, end in segments:
        # Allow a supplied contact just before the first observed motion.
        first = max(previous_end, begin - round(0.18 * fps))
        previous_end = end
        offset = first / fps
        hits = hit_times[(hit_times >= offset) & (hit_times < end / fps)] - offset
        if not len(hits):
            continue
        pixels, confidence = uv[first:end], conf[first:end]
        context = dict(img_size=(camera.width, camera.height), net_kp_uv=lift_net,
                       hit_times=hits, model=model)
        calls = {
            "B": (physics_fit.fit_rally, (pixels, confidence, camera, fps, hits), {}),
            "C": (lift.reconstruct, (pixels, confidence, court, fps), context),
            "H": (hybrid.fit, (pixels, confidence, court, fps), context),
        }
        for method, (run, args, kwargs) in calls.items():
            start = perf_counter()
            fit = run(*args, **kwargs)
            reports[method]["seconds"] += perf_counter() - start
            xyz = fit if method == "C" else fit.xyz
            paths[method][first:end] = np.where(confidence[:, None] > 0, xyz, np.nan)
            if method != "C":
                for key, entries in _fit_report(fit, offset).items():
                    reports[method][key].extend(entries)
    reports["H"]["fit_stats"] = {key: value - before[key] for key, value in physics_fit.FIT_STATS.items()}
    for method, xyz in paths.items():
        reports[method]["xyz"] = _json_array(xyz)
    return paths, reports


def _pixel(point):
    """Convert finite pixel coordinates to OpenCV's integer range."""
    return tuple(np.rint(np.clip(point, -2**29, 2**29)).astype(int))


def _trail(frame, path, end, length, color, thickness):
    """Draw the recent part of an (N, 2) path in pixels with fading opacity."""
    start = max(0, end - length)
    missing = np.flatnonzero(~np.isfinite(path[start:end + 1]).all(axis=1))
    if missing.size:
        start += missing[-1] + 1
    for i in range(start + 1, end + 1):
        segment = path[i-1:i+1]
        height, width = frame.shape[:2]
        visible, a, b = cv2.clipLine((0, 0, width, height), *map(_pixel, segment))
        if not visible:
            continue
        pad = thickness + 2
        x = max(0, min(a[0], b[0]) - pad)
        y = max(0, min(a[1], b[1]) - pad)
        roi = frame[y:max(a[1], b[1]) + pad + 1, x:max(a[0], b[0]) + pad + 1]
        layer = roi.copy()
        cv2.line(layer, (a[0] - x, a[1] - y), (b[0] - x, b[1] - y),
                 color, thickness, cv2.LINE_AA)
        opacity = 0.9 * (1 - (end - i) / length)
        cv2.addWeighted(layer, opacity, roi, 1 - opacity, 0, dst=roi)


def _overlay(path, target, interval, cam, fps, uv, projections):
    """Write a BGR overlay MP4 at fps Hz with (N, 2) pixel paths."""
    writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                             (cam.width, cam.height))
    try:
        if not writer.isOpened():
            raise OSError(f"Could not open video writer for {target}")
        length = max(1, int(round(fps * 0.5)))
        for index, frame in enumerate(_video_frames(path, interval, "Overlay", rgb=False)):
            for method in ("B", "C", "H"):
                _trail(frame, projections[method], index, length, _COLORS[method],
                       3 if method == "H" else 1)
            if np.isfinite(uv[index]).all():
                center = _pixel(uv[index])
                radius = max(3, round(cam.width / 320))
                cv2.circle(frame, center, radius + 1, (12, 12, 12), 2, cv2.LINE_AA)
                cv2.circle(frame, center, radius, (235, 250, 245), 1, cv2.LINE_AA)
            writer.write(frame)
    finally:
        writer.release()


def _plots(out, paths, reports):
    """Write overhead and side PNGs for (N, 3) paths and bounces in metres."""
    bounces = [(method, bounce) for method in paths
               for bounce in reports[method].get("bounces", [])]
    finite = [xyz[np.isfinite(xyz).all(axis=1)] for xyz in paths.values()]
    finite.extend(np.asarray(bounce["xyz"])[None] for _, bounce in bounces)
    points = np.concatenate([*finite, [[-DOUBLES_HALF_WIDTH, -HALF_LENGTH, 0],
                                      [DOUBLES_HALF_WIDTH, HALF_LENGTH, 4]]])
    left, near, low = points.min(axis=0)
    right, far, high = points.max(axis=0)

    for overhead in (True, False):
        width, height = (760, 880) if overhead else (1080, 510)
        image = np.full((height, width, 3), (36, 41, 48), dtype=np.uint8)
        if overhead:
            lo, hi = np.array([left, near]) - 1, np.array([right, far]) + 1
        else:
            lo, hi = np.array([near, low]) - 1, np.array([far, high]) + 1
        span = hi - lo
        scale = np.array([width - 100, height - 135]) / span
        if overhead:
            scale[:] = scale.min()
        center = (lo + hi) / 2
        origin = np.array([width / 2, height / 2 + 12])

        def project(coordinates):
            return (np.asarray(coordinates) - center) * scale * [1, -1] + origin

        def line(a, b, color, thickness=1):
            cv2.line(image, _pixel(project(a)), _pixel(project(b)), color, thickness, cv2.LINE_AA)

        def label(message, point, color=_LABEL, size=0.48):
            cv2.putText(image, message, point, cv2.FONT_HERSHEY_SIMPLEX,
                        size, color, 1, cv2.LINE_AA)

        court_color = (170, 180, 188)
        if overhead:
            corner_a = _pixel(project((-DOUBLES_HALF_WIDTH, -HALF_LENGTH)))
            corner_b = _pixel(project((DOUBLES_HALF_WIDTH, HALF_LENGTH)))
            cv2.rectangle(image, corner_a, corner_b, (84, 65, 47), cv2.FILLED)
            cv2.rectangle(image, corner_a, corner_b, court_color, 1, cv2.LINE_AA)
            for x in (-SINGLES_HALF_WIDTH, SINGLES_HALF_WIDTH):
                line((x, -HALF_LENGTH), (x, HALF_LENGTH), court_color)
            for y in (-SERVICE_LINE_Y, SERVICE_LINE_Y):
                line((-SINGLES_HALF_WIDTH, y), (SINGLES_HALF_WIDTH, y), court_color)
            line((0, -SERVICE_LINE_Y), (0, SERVICE_LINE_Y), court_color)
            line((-DOUBLES_HALF_WIDTH, 0), (DOUBLES_HALF_WIDTH, 0), _LABEL, 2)
            label("Overhead  |  lateral x and court length y (m)", (28, 34), size=0.65)
        else:
            step = max(1, np.ceil((high - low) / 6))
            for z in np.arange(np.ceil(low / step) * step, high + 0.01, step):
                line((lo[0], z), (hi[0], z), (61, 65, 70))
                label(f"{z:g}", _pixel(project((lo[0], z)) + [-22, 4]), size=0.4)
            line((-HALF_LENGTH, 0), (HALF_LENGTH, 0), court_color, 2)
            line((0, 0), (0, NET_HEIGHT_CENTER), _LABEL, 2)
            label("Net", _pixel(project((0, NET_HEIGHT_CENTER)) + [8, -5]))
            for y in (-HALF_LENGTH, -SERVICE_LINE_Y, 0, SERVICE_LINE_Y, HALF_LENGTH):
                line((y, -0.1), (y, 0.1), court_color)
                label(f"{y:g}", _pixel(project((y, 0)) + [-10, 22]))
            label("Side  |  court length y and height z (m)", (28, 34), size=0.65)

        axes = (0, 1) if overhead else (1, 2)
        for i, (method, xyz) in enumerate(paths.items()):
            path = project(xyz[:, axes])
            valid = np.isfinite(path).all(axis=1)
            edges = np.flatnonzero(np.diff(np.r_[False, valid, False]))
            for start, end in edges.reshape(-1, 2):
                if end - start == 1:
                    cv2.circle(image, _pixel(path[start]), 2, _COLORS[method], cv2.FILLED, cv2.LINE_AA)
                else:
                    vertices = np.rint(path[start:end]).astype(np.int32)
                    cv2.polylines(image, [vertices], False, _COLORS[method],
                                  {"B": 6, "C": 1, "H": 2}[method], cv2.LINE_AA)
            label(method, (28 + i * 54, height - 21), _COLORS[method])

        for method, bounce in bounces:
            position = np.asarray(bounce["xyz"])[list(axes)]
            point = _pixel(project(position))
            color = _IN if bounce["is_in"] else _OUT
            marker = cv2.MARKER_DIAMOND if method == "H" else cv2.MARKER_CROSS
            cv2.drawMarker(image, point, color, marker, 12, 2, cv2.LINE_AA)
        label("In", (205, height - 21), _IN)
        label("Out", (248, height - 21), _OUT)
        target = out / ("overhead.png" if overhead else "side.png")
        if not cv2.imwrite(str(target), image):
            raise OSError(f"Could not write {target}")


def _print_summary(results, projections, hit_sources):
    """Print calibration, detection, and per-shot reprojection errors in pixels."""
    uv = np.asarray(results["uv"], dtype=float)
    seen = np.asarray(results["conf"]) > 0
    hits = results["hit_times"]
    print(f"Calibration error {results['calibration_error_px']:.2f} px")
    print(f"Detection rate {seen.mean():.1%} ({seen.sum()}/{len(seen)})")
    print("Hits (s) " + (", ".join(f"{time:.3f} ({source})" for time, source in zip(hits, hit_sources))
                         or "none"))
    times = np.arange(len(uv)) / results["fps"]
    for method in _COLORS:
        report = results[method]
        if "shots" in report:
            rms = [shot["rms_px"] for shot in report["shots"]]
        else:
            projected = projections[method]
            errors = np.sum((projected - uv) ** 2, axis=1)
            rms = []
            for start, stop in zip(hits, [*hits[1:], np.inf]):
                valid = seen & np.isfinite(errors) & (times >= start) & (times < stop)
                rms.append(float(np.sqrt(np.mean(errors[valid]))) if valid.any() else None)
        print(f"{method} shot RMS (px) " + (", ".join(
            f"{value:.2f}" if value is not None else "unavailable" for value in rms
        ) or "none"))
        for bounce in report.get("bounces", []):
            x, y, z = bounce["xyz"]
            call = "in" if bounce["is_in"] else "out"
            print(f"  Bounce ({x:.3f}, {y:.3f}, {z:.3f}) m, side {bounce['receiving_side']:+d}, "
                  f"{call}, margin {bounce['line_margin_m']:+.3f} m")


def main():
    """Run B, C, and H on a broadcast clip and save JSON, MP4, and PNGs."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Output timestamps are relative to the first selected video frame.",
    )
    for option in ("video", "wav", "rough", "ckpt", "out"):
        parser.add_argument(f"--{option}", required=True, type=Path)
    parser.add_argument("--frames", type=_frame_range, default=(0, None),
                        help="half-open source frame range start:stop (zero-based)")
    parser.add_argument("--hits", type=_manual_hits,
                        help="comma-separated hit times in source video seconds")
    parser.add_argument("--fps", type=float, help="override video frame rate in Hz")
    args = parser.parse_args()

    # Frame operations run serially across the clip. Keep OpenCV's per-frame
    # worker pool bounded on hosts with many logical cores.
    cv2.setNumThreads(2)
    capture = cv2.VideoCapture(str(args.video))
    try:
        if not capture.isOpened():
            parser.error(f"could not open video {args.video}")
        fps = capture.get(cv2.CAP_PROP_FPS) if args.fps is None else args.fps
    finally:
        capture.release()
    if not np.isfinite(fps) or fps <= 0:
        parser.error("a positive finite frame rate is required")
    rough = json.loads(args.rough.read_text(encoding="utf-8"))
    rough_court = rough.get("court_kp_uv")
    rough_net = rough.get("net_kp_uv")
    if np.shape(rough_court) != (14, 2):
        parser.error("rough marks must contain court_kp_uv (14, 2)")
    if rough_net is not None and np.shape(rough_net) != (3, 2):
        parser.error("net_kp_uv must have shape (3, 2) when supplied")

    print("Sampling background and refining calibration", flush=True)
    samples = video_front._sample_frames(_video_frames(args.video, args.frames, "Background"))
    background = video_front._median(samples)
    if background is None:
        parser.error("the selected video range has no decodable frames")
    img_size = background.shape[1], background.shape[0]
    court, net, info = video_front.refine_keypoints(background, rough_court, rough_net)
    camera = calib.calibrate(court, *img_size, net)
    error = calib.calibration_error(camera, court, net)
    print("Detecting the ball", flush=True)
    uv, conf = video_front.detect_ball(
        _video_frames(args.video, args.frames, "Detection"), background=background,
        background_samples=samples, roi=_play_roi(camera),
    )
    del samples, background
    segments = _moving_segments(uv, conf, fps, img_size[0])
    moving = np.zeros(len(uv), dtype=bool)
    for begin, end in segments:
        moving[begin:end] = True
    uv[~moving], conf[~moving] = np.nan, 0
    source_offset = args.frames[0] / fps
    if args.hits is None:
        audio = video_front.audio_hits(args.wav) - source_offset
        hit_times, hit_sources = _track_hits(uv, conf, segments, fps, audio)
    else:
        hit_times = args.hits - source_offset
        hit_times = hit_times[(hit_times >= 0) & (hit_times < len(uv) / fps)]
        hit_sources = ["manual"] * len(hit_times)

    torch.set_num_threads(1)
    model = lift.load(args.ckpt, "cpu")
    # The lifting model needs all three net features even when the image can't
    # supply them. Reproject missing points with the camera fitted above.
    projected_net = camera.project(NET_TOP_POINTS_3D)
    lift_net = (projected_net if net is None
                else np.where(np.isfinite(net).all(axis=1, keepdims=True), net, projected_net))
    print("Running B, C, and H", flush=True)
    paths, reports = _reconstruct_segments(uv, conf, segments, hit_times, camera, court, lift_net,
                                           fps, model)
    results = {
        "fps": fps,
        "img_size": img_size,
        "court_kp_uv": _json_array(court),
        "net_kp_uv": _json_array(net) if net is not None else None,
        "calibration_error_px": error,
        "line_rms_px": info["line_rms_px"] if np.isfinite(info["line_rms_px"]) else None,
        "uv": _json_array(uv),
        "conf": conf.tolist(),
        "hit_times": hit_times.tolist(),
        **reports,
    }

    args.out.mkdir(parents=True, exist_ok=True)
    projections = {method: camera.project(xyz) for method, xyz in paths.items()}
    print("Writing clip outputs", flush=True)
    _overlay(args.video, args.out / "overlay.mp4", args.frames, camera, fps, uv, projections)
    _plots(args.out, paths, results)
    (args.out / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n",
                                          encoding="utf-8")
    _print_summary(results, projections, hit_sources)


if __name__ == "__main__":
    main()
