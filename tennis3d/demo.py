"""Shot statistics and OpenCV rendering for the tennis reconstruction demo."""

from dataclasses import dataclass

import cv2
import numpy as np

from . import calib, court
from .camera import Camera
from .metrics import net_crossings


_NAVY = (15, 26, 43)
_WHITE = (240, 245, 250)
_MUTED = (175, 190, 209)
_BALL = (255, 235, 60)
_IN = (60, 220, 90)
_OUT = (240, 70, 70)
_SHADOW = (44, 61, 79)
_MISSING = -(1 << 30)
_METHOD_NAMES = {"B": "Physics baseline", "C": "Learned lifting", "H": "Hybrid"}

_D, _L, _S, _Y = (court.DOUBLES_HALF_WIDTH, court.HALF_LENGTH,
                   court.SINGLES_HALF_WIDTH, court.SERVICE_LINE_Y)
_GROUND = np.array(
    [[(x, -_L, 0), (x, _L, 0)] for x in (-_D, -_S, _S, _D)]
    + [[(-_D, y, 0), (_D, y, 0)] for y in (-_L, _L)]
    + [[(-_S, y, 0), (_S, y, 0)] for y in (-_Y, _Y)]
    + [[(0, -_Y, 0), (0, _Y, 0)]]
)
_NET_LEFT, _NET_RIGHT, _NET_CENTER = court.NET_TOP_POINTS_3D
_COURT_LINES = np.concatenate((
    _GROUND,
    [[_NET_LEFT * [1, 1, 0], _NET_LEFT], [_NET_RIGHT * [1, 1, 0], _NET_RIGHT],
     [_NET_LEFT, _NET_CENTER], [_NET_CENTER, _NET_RIGHT]],
))

# Low segments are cyan, high segments are magenta.
_TRAIL_PALETTE = [tuple(map(int, rgb)) for rgb in np.rint(
    np.linspace((51, 222, 246), (232, 112, 250), 32)
)]


def _bounce_fields(p):
    x, y = p[:2]
    side = 1 if y > 0 else -1
    margin = min(court.SINGLES_HALF_WIDTH - abs(x), court.HALF_LENGTH - abs(y))
    return side, court.is_in((x, y), side), float(margin)


def _shot_data(xyz, fps, hit_times):
    """Compute shot statistics together with their start and bounce frame indices."""
    times = np.arange(len(xyz)) / fps
    starts = np.searchsorted(times, hit_times)
    stops = np.r_[starts[np.isfinite(hit_times)][1:], len(xyz)]
    stop_iter = iter(stops)
    stats, contacts = [], []
    for t_hit, start in zip(hit_times, starts):
        row = dict(t_hit=float(t_hit), speed_kmh=None, net_clearance_m=None,
                   bounce_xyz=None, receiving_side=None, is_in=None, margin_m=None)
        stats.append(row)
        contacts.append(None)
        if not np.isfinite(t_hit):
            continue
        stop = next(stop_iter)
        window = xyz[start:stop]
        indices = np.flatnonzero(np.isfinite(window).all(axis=1))
        path = window[indices]
        if len(path) >= 3:
            row["speed_kmh"] = float(
                np.linalg.norm(path[2] - path[0]) * fps * 3.6 / (indices[2] - indices[0])
            )

        crossings = net_crossings(path, times[start + indices])
        if crossings:
            row["net_clearance_m"] = crossings[0][2]

        dz = np.diff(path[:, 2])
        slopes = np.flatnonzero(dz)
        # Ignore level steps so a flat minimum must still be followed by a rise.
        minima = slopes[:-1][(dz[slopes[:-1]] < 0) & (dz[slopes[1:]] > 0)] + 1
        low = minima[path[minima, 2] < 0.1]
        if low.size:
            i = low[0]
            row["bounce_xyz"] = path[i].tolist()
            row["receiving_side"], row["is_in"], row["margin_m"] = _bounce_fields(path[i])
            contacts[-1] = int(start + indices[i])
    return stats, starts, contacts


def shot_stats(xyz, fps, hit_times) -> list[dict]:
    """Measure shots in metres and km/h from a path sampled at fps."""
    xyz = np.asarray(xyz, dtype=float).reshape(-1, 3)
    return _shot_data(xyz, fps, np.asarray(hit_times, dtype=float))[0]


def view_camera(t_s, width, height) -> Camera:
    """Orbit 40 degrees in 20 seconds, then return on the same arc."""
    angle = np.deg2rad(20) * (1 - np.cos(np.pi * t_s / 20))
    eye = (30 * np.sin(angle), -30 * np.cos(angle), 12)
    return Camera.look_at(eye, (0, 0, 0.5), min(1.22 * width, 1.55 * height), width, height)


def _pixels(uv):
    visible = np.isfinite(uv).all(axis=-1)
    pixels = np.full(uv.shape, _MISSING, dtype=np.int32)
    pixels[visible] = np.rint(np.clip(uv[visible], -(1 << 26), 1 << 26)).astype(np.int32)
    return pixels


def _project(cam, xyz):
    return _pixels(cam.project(xyz))


def _segments(img, points, color, thickness=1):
    for a, b in points:
        if a[0] != _MISSING and b[0] != _MISSING:
            cv2.line(img, a, b, color, thickness, cv2.LINE_AA)


def draw_court(img, cam):
    """Draw white court markings, net posts and the top of the net."""
    points = _project(cam, _COURT_LINES.reshape(-1, 3)).reshape(-1, 2, 2)
    _segments(img, points, _WHITE)


def _polyline(img, points, color, thickness):
    points = points[points[:, 0] != _MISSING]
    if len(points) >= 2:
        cv2.polylines(img, [points], False, color, thickness, cv2.LINE_AA)


def draw_path(img, cam, xyz, color, thickness=2, shadow=True):
    """Draw a path and its optional ground shadow in RGB."""
    path = np.asarray(xyz, dtype=float).reshape(-1, 3)
    path = path[np.isfinite(path).all(axis=1)]
    if shadow:
        ground = path.copy()
        ground[:, 2] = 0
        darker = tuple(round(channel * 0.38) for channel in color)
        _polyline(img, _project(cam, ground), darker, thickness)
    _polyline(img, _project(cam, path), color, thickness)


def _circle(img, point, radius, color, thickness):
    x, y = point
    height, width = img.shape[:2]
    pad = radius + max(thickness, 1)
    if -pad <= x < width + pad and -pad <= y < height + pad:
        cv2.circle(img, point, radius, color, thickness, cv2.LINE_AA)


def draw_ball(img, cam, p, radius_px=7, color=_BALL):
    """Draw the projected ball in RGB."""
    point = _project(cam, np.asarray(p, dtype=float).reshape(1, 3))[0]
    _circle(img, point, radius_px, color, cv2.FILLED)


def _rings(img, points, calls, radius, thickness):
    for point, is_in in zip(points, calls):
        _circle(img, point, radius, _IN if is_in else _OUT, thickness)


def draw_bounces(img, cam, bounces):
    """Draw green rings for in and red rings for out."""
    if len(bounces):
        positions, calls = zip(*bounces)
        _rings(img, _project(cam, np.asarray(positions, dtype=float)), calls, 10, 2)


def _label(img, message, x, y, font_size, scale, color=_WHITE, max_width=None):
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_size *= scale
    thickness = max(1, round(1.6 * scale))
    if max_width is not None:
        text_width = cv2.getTextSize(message, font, font_size, thickness)[0][0]
        if text_width > max_width:
            font_size *= max_width / text_width
    cv2.putText(img, message, (x, y), font, font_size, color, thickness, cv2.LINE_AA)


def _title(img, message, scale):
    height = max(1, round(49 * scale))
    img[:height] = _NAVY
    _label(img, message, round(20 * scale), round(32 * scale), 0.76, scale,
           max_width=max(1, img.shape[1] - round(40 * scale)))


@dataclass
class _Bounce:
    frame: int
    xyz: np.ndarray
    is_in: bool
    margin: float
    observed: bool


def _prefer_fit_bounces(xyz, starts, stats, contacts, shots, hit_indices):
    """Use fitted contact positions while retaining frame-based observation checks."""
    stops = np.r_[starts[1:], len(xyz)]
    for i, shot_index in enumerate(hit_indices):
        if shot_index >= len(shots):
            break
        position = np.asarray(shots[shot_index].get("bounce_xyz"), dtype=float)
        if position.shape != (3,) or not np.isfinite(position).all():
            continue

        side, is_in, margin = _bounce_fields(position)
        stats[i].update(bounce_xyz=position.tolist(), receiving_side=side,
                        is_in=is_in, margin_m=margin)
        if contacts[i] is None:
            # The report gives the position, but a contact can fall between
            # samples or follow the last sample without a visible turn upward.
            path = xyz[starts[i]:stops[i]]
            indices = np.flatnonzero(np.isfinite(path).all(axis=1))
            if indices.size:
                distances = np.linalg.norm(path[indices] - position, axis=1)
                contacts[i] = int(starts[i] + indices[np.argmin(distances)])


def _shot_bounces(uv, stats, contacts, fps):
    """Attach observation coverage to the first reconstructed bounce of each shot."""
    detections = np.asarray([p if p is not None else (None, None) for p in uv],
                            dtype=float).reshape(-1, 2)
    detected = np.flatnonzero(np.isfinite(detections).all(axis=1))
    calls = []
    window = 0.25 * fps
    for stat, frame in zip(stats, contacts):
        if frame is None:
            calls.append(None)
            continue
        first = np.searchsorted(detected, frame - window)
        observed = bool(first < len(detected) and detected[first] <= frame + window)
        calls.append(_Bounce(frame, np.asarray(stat["bounce_xyz"]),
                             stat["is_in"], stat["margin_m"], observed))
    return calls


@dataclass
class _Context:
    size: tuple[int, int]
    split: tuple[int, int]
    scale: float
    fps: float
    trail: int
    xyz: np.ndarray
    ground: np.ndarray
    colors: list
    clip_path: np.ndarray
    clip_bounces: np.ndarray
    bounce_xyz: np.ndarray
    bounces: list[_Bounce]
    bounce_frames: np.ndarray
    overhead: np.ndarray
    overhead_bounces: np.ndarray
    info: np.ndarray
    shot_index: np.ndarray
    starts: np.ndarray
    stats: list
    shot_calls: list[_Bounce | None]
    first_bounces: list[_Bounce]
    first_bounce_frames: np.ndarray
    clip_title: np.ndarray
    views: list[Camera]
    view_courts: np.ndarray
    bounce_counts: np.ndarray


def _overhead_view(width, height, scale, positions):
    img = np.full((height, width, 3), _NAVY, dtype=np.uint8)
    header = round(49 * scale)
    center = np.array([width / 2, (height + header) / 2])
    pixels_per_m = min(0.85 * width / (2 * _L), 0.86 * (height - header) / (2 * _D))
    axes = [pixels_per_m, -pixels_per_m]

    def project(p):
        return _pixels(p[..., [1, 0]] * axes + center)

    _segments(img, project(_GROUND), _WHITE)
    _segments(img, project(np.array([[(0, -_D, 0), (0, _D, 0)]])), _MUTED)
    _title(img, "Bounces (overhead)", scale)
    return img, project(positions)


def make_context(results, method="H", size=(1920, 1080), trail_s=0.6):
    """Prepare render data shared by the frames of a results.json reconstruction."""
    width, height = size
    if min(size) < 2 or not np.isfinite(trail_s) or trail_s < 0:
        raise ValueError("size must be at least 2x2 and trail_s must be non-negative")
    left = min(width - 1, max(1, round(width * 0.6)))
    top = min(height - 1, max(1, round(height * 0.6)))
    scale = min(width / 1920, height / 1080)
    fps = float(results["fps"])
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("results fps must be positive and finite")
    report = results[method]
    xyz = np.asarray(report["xyz"], dtype=float)
    if xyz.shape == (0,):
        xyz = xyz.reshape(0, 3)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError("results xyz must have shape (N, 3)")
    valid = np.isfinite(xyz).all(axis=1)
    ground = xyz.copy()
    ground[valid, 2] = 0

    hits = np.asarray(results["hit_times"], dtype=float)
    finite_hits = np.isfinite(hits)
    hits = hits[finite_hits]
    if np.any(np.diff(hits) < 0):
        raise ValueError("hit times must be sorted")
    stats, starts, contacts = _shot_data(xyz, fps, hits)
    _prefer_fit_bounces(xyz, starts, stats, contacts, report.get("shots") or [],
                        np.flatnonzero(finite_hits))
    shot_index = np.searchsorted(starts, np.arange(len(xyz)), side="right") - 1
    uv = results.get("uv")
    shot_calls = _shot_bounces(uv if uv is not None else (), stats, contacts, fps)
    first_bounces = [event for event in shot_calls if event is not None]
    first_bounce_frames = np.array([event.frame for event in first_bounces], dtype=int)
    bounces = [event for event in first_bounces if event.observed]
    bounce_frames = np.array([event.frame for event in bounces], dtype=int)
    bounce_xyz = np.array([event.xyz for event in bounces]).reshape(-1, 3)
    image_width, image_height = results["img_size"]
    net = results.get("net_kp_uv")
    if net is not None:
        net = np.asarray(net, dtype=float)
    cam = calib.calibrate(results["court_kp_uv"], image_width, image_height, net)
    panel_scale = np.diag([left / image_width, top / image_height, 1])
    clip_cam = Camera(panel_scale @ cam.K, cam.R, cam.t, left, top)
    heights = np.where(valid, xyz[:, 2], 0)
    shades = np.rint(np.clip(heights / 4, 0, 1) * (len(_TRAIL_PALETTE) - 1)).astype(int)
    colors = [_TRAIL_PALETTE[i] for i in shades]
    overhead, overhead_bounces = _overhead_view(left, height - top, scale, bounce_xyz)

    info = np.full((height - top, width - left, 3), _NAVY, dtype=np.uint8)
    runtime = report.get("seconds")
    method_text = f"{_METHOD_NAMES.get(method, 'Method')} ({method})"
    if runtime is not None:
        method_text += f": {runtime:.0f} s on CPU for {len(xyz) / fps:.0f} s of video"
    _label(info, method_text, round(34 * scale), round(373 * scale), 0.70, scale,
           _MUTED, max_width=max(1, width - left - round(68 * scale)))
    header = np.full((max(1, round(34 * scale)), max(1, round(410 * scale)), 3),
                     _NAVY, dtype=np.uint8)
    _label(header, "Source clip + our 3D, reprojected", round(12 * scale),
           round(24 * scale), 0.69, scale, max_width=max(1, header.shape[1] - round(24 * scale)))
    frame_numbers = np.arange(len(xyz))
    views = [view_camera(i / fps, width - left, top) for i in frame_numbers]
    view_courts = np.array([
        _project(view, _COURT_LINES.reshape(-1, 3)).reshape(-1, 2, 2) for view in views
    ])
    bounce_counts = np.searchsorted(bounce_frames, frame_numbers, side="right")
    return _Context(size, (left, top), scale, fps, round(trail_s * fps), xyz, ground,
                    colors, _project(clip_cam, xyz), _project(clip_cam, bounce_xyz),
                    bounce_xyz, bounces, bounce_frames, overhead, overhead_bounces,
                    info, shot_index, starts, stats, shot_calls, first_bounces,
                    first_bounce_frames, header, views, view_courts, bounce_counts)


def _colored_path(img, points, colors, thickness):
    indices = np.flatnonzero(points[:, 0] != _MISSING)
    for a, b in zip(indices[:-1], indices[1:]):
        cv2.line(img, points[a], points[b], colors[b], thickness, cv2.LINE_AA)


def _shot_panel(img, index, ctx, frame):
    scale = ctx.scale
    x = round(34 * scale)
    max_width = max(1, img.shape[1] - 2 * x)

    def label(message, y, font_size, color=_WHITE):
        _label(img, message, x, round(y * scale), font_size, scale, color, max_width)

    label(f"Shot {index + 1}" if index >= 0 else "Shot --", 83, 1.35)
    stat = ctx.stats[index] if index >= 0 else {}
    speed, clearance = stat.get("speed_kmh"), stat.get("net_clearance_m")
    label("Speed   " + ("--" if speed is None else f"{speed:.0f} km/h"), 146, 0.85)
    label("Net clearance   " + ("--" if clearance is None else f"{clearance * 100:.0f} cm"),
          196, 0.85)
    bounce = ctx.shot_calls[index] if index >= 0 else None
    is_last_shot = index >= 0 and index == len(ctx.stats) - 1
    missing_bounce_frame = bounce is None and (is_last_shot or stat.get("bounce_xyz") is not None)
    if missing_bounce_frame or (bounce is not None and not bounce.observed):
        label("no call (ball left view)", 264, 0.90, _MUTED)
    elif bounce is None or bounce.frame > frame:
        label("Call   --", 264, 0.90, _MUTED)
    else:
        label(f"{'IN' if bounce.is_in else 'OUT'}   /   Margin {bounce.margin * 100:+.1f} cm",
              264, 0.94, _IN if bounce.is_in else _OUT)


def compose_frame(src_rgb, frame_index, ctx) -> np.ndarray:
    """Compose a single RGB output frame from the corresponding source image."""
    width, height = ctx.size
    left, top = ctx.split
    scale = ctx.scale
    frame = np.empty((height, width, 3), dtype=np.uint8)
    source = frame[:top, :left]
    spatial = frame[:top, left:]
    overhead = frame[top:, :left]
    info = frame[top:, left:]
    source[:] = cv2.resize(src_rgb, (left, top), interpolation=cv2.INTER_LINEAR)
    spatial[:] = _NAVY
    overhead[:] = ctx.overhead
    info[:] = ctx.info

    end = min(frame_index + 1, len(ctx.xyz))
    start = max(0, frame_index - ctx.trail)
    available = 0 <= frame_index < len(ctx.xyz)
    index = int(ctx.shot_index[end - 1]) if end > 0 else -1
    n_bounces = ctx.bounce_counts[frame_index] if available else (len(ctx.bounces) if end else 0)
    calls = [bounce.is_in for bounce in ctx.bounces[:n_bounces]]
    trail_width = max(1, round(3 * scale))
    ring_width = max(1, round(2 * scale))
    ring_radius = max(2, round(10 * scale))
    ball_radius = max(2, round(7 * scale))

    caption = ctx.clip_title
    pad = round(12 * scale)
    caption_bottom = top - pad
    region = source[caption_bottom - caption.shape[0]:caption_bottom, pad:pad + caption.shape[1]]
    cv2.addWeighted(region, 0.22, caption, 0.78, 0, dst=region)
    _colored_path(source, ctx.clip_path[start:end], ctx.colors[start:end], trail_width)
    _rings(source, ctx.clip_bounces[:n_bounces], calls, ring_radius, ring_width)
    if available:
        _circle(source, ctx.clip_path[frame_index], ball_radius, _BALL, cv2.FILLED)
    if available:
        cam = ctx.views[frame_index]
        _segments(spatial, ctx.view_courts[frame_index], _WHITE)
    else:
        cam = view_camera(frame_index / ctx.fps, width - left, top)
        draw_court(spatial, cam)
    shot_start = int(ctx.starts[index]) if index >= 0 else start
    path = ctx.xyz[shot_start:end]
    projected = _project(cam, path)
    _polyline(spatial, _project(cam, ctx.ground[shot_start:end]), _SHADOW, trail_width)
    _colored_path(spatial, projected, ctx.colors[shot_start:end], trail_width)
    _rings(spatial, _project(cam, ctx.bounce_xyz[:n_bounces]), calls, ring_radius, ring_width)
    if available:
        _circle(spatial, projected[-1], ball_radius, _BALL, cv2.FILLED)
    _title(spatial, "Our 3D reconstruction", scale)

    _rings(overhead, ctx.overhead_bounces[:n_bounces], calls, ring_radius, ring_width)
    _shot_panel(info, index, ctx, frame_index)
    return frame


def _zoom_inset(frame, src_rgb, frame_index, ctx):
    """Overlay a 3x crop and call if the closest first bounce was observed."""
    if not ctx.first_bounces:
        return
    nearest = int(np.argmin(np.abs(ctx.first_bounce_frames - frame_index)))
    bounce = ctx.first_bounces[nearest]
    if not bounce.observed:
        return
    point = ctx.clip_bounces[np.searchsorted(ctx.bounce_frames, bounce.frame)]
    left, top = ctx.split
    if not (0 <= point[0] < left and 0 <= point[1] < top):
        return
    src_height, src_width = src_rgb.shape[:2]
    scale = ctx.scale
    inset_width, inset_height = max(1, round(left * 0.34)), max(1, round(top * 0.34))
    crop_width = max(1, round(inset_width * src_width / (3 * left)))
    crop_height = max(1, round(inset_height * src_height / (3 * top)))
    center_x = round(point[0] * src_width / left)
    center_y = round(point[1] * src_height / top)
    crop_x = min(max(0, center_x - crop_width // 2), src_width - crop_width)
    crop_y = min(max(0, center_y - crop_height // 2), src_height - crop_height)
    crop = src_rgb[crop_y:crop_y + crop_height, crop_x:crop_x + crop_width]

    pad = max(1, round(16 * scale))
    x, y = max(0, left - inset_width - pad), max(0, top - inset_height - pad)
    source = frame[:top, :left]
    inset = source[y:y + inset_height, x:x + inset_width]
    cv2.resize(crop, (inset_width, inset_height), dst=inset, interpolation=cv2.INTER_LINEAR)
    color = _IN if bounce.is_in else _OUT
    marker = (round((center_x - crop_x) * inset_width / crop_width),
              round((center_y - crop_y) * inset_height / crop_height))
    _circle(inset, marker, max(3, round(12 * scale)), color, max(1, round(2 * scale)))
    band = max(1, round(38 * scale))
    inset[-band:] = _NAVY
    call = "IN" if bounce.is_in else "OUT"
    _label(inset, f"{call} by {abs(bounce.margin) * 100:.1f} cm", round(12 * scale),
           inset_height - round(12 * scale), 0.75, scale, color,
           max(1, inset_width - round(24 * scale)))
    cv2.rectangle(inset, (0, 0), (inset_width - 1, inset_height - 1),
                  color, max(1, round(2 * scale)), cv2.LINE_AA)


def _title_banner(frame, title, ctx):
    """Overlay an opening title near the top of the source panel."""
    left, top = ctx.split
    scale = ctx.scale
    pad = max(1, round(18 * scale))
    y = pad
    source = frame[:top, :left]
    band = source[y:y + round(63 * scale), pad:max(pad, left - pad)]
    if not band.size:
        return
    band[:] = _NAVY
    _label(band, title, round(18 * scale), round(42 * scale), 1.13, scale,
           max_width=max(1, band.shape[1] - round(36 * scale)))
