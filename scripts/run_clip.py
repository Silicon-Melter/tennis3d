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


def _mask_large_foreground(frames, background):
    """Suppress player-sized foreground regions during a ball tracking retry."""
    scale = max(background.shape[:2]) / 1280
    radius = max(2, round(3 * scale))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    for frame in frames:
        difference = cv2.absdiff(frame, background)
        foreground = cv2.bitwise_not(cv2.inRange(difference, (0, 0, 0), (22, 22, 22)))
        regions = cv2.morphologyEx(foreground, cv2.MORPH_CLOSE, kernel)
        _, labels, stats, _ = cv2.connectedComponentsWithStats(regions)
        large = stats[:, cv2.CC_STAT_AREA] > 280 * scale**2
        large[0] = False
        mask = cv2.dilate(large[labels].astype(np.uint8), kernel)
        yield np.where(mask[..., None], background, frame)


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


def _fit_report(fit):
    """Report per-shot contact positions in metres and reprojection RMS in pixels."""
    shots = []
    valid_shots = [shot for shot in fit.shots if np.isfinite(shot.t_hit)]
    contacts = fit._contacts or [(shot.bounce_time, shot.bounce_xyz) for shot in valid_shots
                                  if np.isfinite(shot.bounce_time)]
    for shot in fit.shots:
        shots.append({
            "t_hit": float(shot.t_hit) if np.isfinite(shot.t_hit) else None,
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


def _reconstruct(uv, conf, hit_times, camera, court, lift_net, fps, model):
    """Return method reports and (N, 3) paths in metres for the same clip.

    Use (N, 2) detections in pixels, (N,) confidences, hit times in seconds,
    court (14, 2) and net (3, 2) landmarks in pixels, and fps in Hz.
    """
    inputs = uv, conf, court, fps
    context = dict(img_size=(camera.width, camera.height), net_kp_uv=lift_net,
                   hit_times=hit_times, model=model)

    start = perf_counter()
    baseline = physics_fit.fit_rally(uv, conf, camera, fps, hit_times)
    baseline_seconds = perf_counter() - start

    start = perf_counter()
    lifted = lift.reconstruct(*inputs, **context)
    lifted_seconds = perf_counter() - start

    before = physics_fit.FIT_STATS.copy()
    start = perf_counter()
    refined = hybrid.fit(*inputs, **context)
    refined_seconds = perf_counter() - start
    fit_stats = {key: value - before[key] for key, value in physics_fit.FIT_STATS.items()}

    paths = {"B": baseline.xyz, "C": lifted, "H": refined.xyz}
    reports = {
        "B": {"seconds": baseline_seconds, **_fit_report(baseline)},
        "C": {"seconds": lifted_seconds},
        "H": {"seconds": refined_seconds, **_fit_report(refined), "fit_stats": fit_stats},
    }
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


def _print_summary(results, projections, hit_source, turns):
    """Print calibration, detection, and per-shot reprojection errors in pixels."""
    uv = np.asarray(results["uv"], dtype=float)
    seen = np.asarray(results["conf"]) > 0
    hits = results["hit_times"]
    print(f"Calibration error {results['calibration_error_px']:.2f} px")
    print(f"Detection rate {seen.mean():.1%} ({seen.sum()}/{len(seen)})")
    hit_labels = ", ".join(
        f"{time:.3f} ({source})" for time, source in zip(hits, results["hit_sources"])
    )
    print(f"Hits (s) [{hit_source}] " + (hit_labels or "none"))
    hit_set = set(hits)
    candidates = [(time, "onset") for time in results["onsets"]]
    candidates.extend((time, "turn") for time in turns)
    for time, source in sorted(candidates):
        print(f"  Candidate {time:.3f} s {'hit' if time in hit_set else 'other'} {source}")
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
    hit_options = parser.add_mutually_exclusive_group()
    hit_options.add_argument("--hits", type=_manual_hits,
                             help="comma-separated hit times in source video seconds")
    hit_options.add_argument("--audio-hits", action="store_true",
                             help="treat every audio onset as a racket hit")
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
        background_samples=samples,
    )
    source_start = args.frames[0] / fps
    source_end = (args.frames[0] + len(uv)) / fps
    if args.hits is None:
        source_onsets = video_front.audio_hits(args.wav)
        hit_source = "audio" if args.audio_hits else "audio+physics"
    else:
        source_onsets = args.hits
        hit_source = "manual"
    selected = (source_onsets >= source_start) & (source_onsets < source_end)
    onsets = source_onsets[selected] - source_start
    hit_times = onsets
    if hit_source == "audio+physics":
        print("Labelling audio onsets and image-track turns", flush=True)
        hit_times = physics_fit.label_onsets(uv, conf, camera, fps, onsets)
        first_hit = hit_times[0] if len(hit_times) else np.inf
        if len(onsets) and onsets[0] < first_hit:
            # The tracker can lock onto moving player edges and lose the
            # opening shots. Retry with large foreground regions masked.
            retry_frames = _video_frames(args.video, args.frames, "Detection retry")
            retry_uv, retry_conf = video_front.detect_ball(
                _mask_large_foreground(retry_frames, background), background=background,
                background_samples=samples,
            )
            if not (np.array_equal(retry_uv, uv, equal_nan=True)
                    and np.array_equal(retry_conf, conf)):
                retry_hits = physics_fit.label_onsets(retry_uv, retry_conf, camera, fps, onsets)
                more_hits = len(retry_hits) > len(hit_times)
                same_finish = (len(retry_hits) == len(hit_times) > 0
                               and retry_hits[-1] == hit_times[-1]
                               and not np.array_equal(retry_hits, hit_times))
                if more_hits or same_finish:
                    uv, conf, hit_times = retry_uv, retry_conf, retry_hits
    del samples, background
    turns = (physics_fit.track_turns(uv, fps, onsets, conf=conf)
             if hit_source == "audio+physics" else [])
    hit_sources = np.where(np.isin(hit_times, onsets), "onset", "turn").tolist()

    torch.set_num_threads(1)
    model = lift.load(args.ckpt, "cpu")
    # The lifting model needs all three net features even when the image can't
    # supply them. Reproject missing points with the camera fitted above.
    projected_net = camera.project(NET_TOP_POINTS_3D)
    lift_net = (projected_net if net is None
                else np.where(np.isfinite(net).all(axis=1, keepdims=True), net, projected_net))
    print("Running B, C, and H", flush=True)
    paths, reports = _reconstruct(uv, conf, hit_times, camera, court, lift_net, fps, model)
    results = {
        "fps": fps,
        "img_size": img_size,
        "court_kp_uv": _json_array(court),
        "net_kp_uv": _json_array(net) if net is not None else None,
        "calibration_error_px": error,
        "line_rms_px": info["line_rms_px"] if np.isfinite(info["line_rms_px"]) else None,
        "uv": _json_array(uv),
        "conf": conf.tolist(),
        "onsets": onsets.tolist(),
        "hit_times": hit_times.tolist(),
        "hit_sources": hit_sources,
        **reports,
    }

    args.out.mkdir(parents=True, exist_ok=True)
    projections = {method: camera.project(xyz) for method, xyz in paths.items()}
    print("Writing clip outputs", flush=True)
    _overlay(args.video, args.out / "overlay.mp4", args.frames, camera, fps, uv, projections)
    _plots(args.out, paths, results)
    (args.out / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n",
                                          encoding="utf-8")
    _print_summary(results, projections, hit_source, turns)


if __name__ == "__main__":
    main()
