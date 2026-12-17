"""Render synthetic tennis in RGB with metric camera-space depth."""

import argparse
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .camera import Camera
from .court import (
    DOUBLES_HALF_WIDTH,
    HALF_LENGTH,
    NET_HEIGHT_POST,
    NET_POST_X,
    SERVICE_LINE_Y,
    SINGLES_HALF_WIDTH,
    net_height,
)
from .dataset import load_rally
from .physics import BALL_RADIUS
from .rally import Event, Rally


BALL_COLOR = (205, 220, 60)
LINE_COLOR = (245, 245, 245)
COURT_COLOR = (40, 90, 160)
SURROUND_COLOR = (50, 120, 70)
NET_COLOR = (25, 25, 25)
SKY_COLOR = (170, 200, 230)

_POST_RADIUS = 0.04
_NET_TAPE_HEIGHT = 0.05
_PLAYER_HALF_SIZE = np.array([0.25, 0.15, 0.9])
_BOX_SIGNS = np.array([(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
_EXPOSURE_SAMPLES = 9
_BACKGROUND_GRID = 3
_BALL_GRID = 5


def _subpixel_offsets(size):
    """Return evenly spaced sample offsets from the pixel centre in pixels."""
    return (np.arange(size) + 0.5) / size - 0.5


def _pixel_rays(inverse_intrinsics, rows, columns):
    u, v = np.meshgrid(
        np.arange(columns.start, columns.stop), np.arange(rows.start, rows.stop),
    )
    pixels = np.stack((u, v, np.ones_like(u)), axis=-1)
    rays = pixels @ inverse_intrinsics.T
    # A ray parameter of one advances one metre along camera Z.
    return rays / rays[..., 2, None]


def _plane_depth(offset, direction):
    return np.divide(offset, direction, out=np.zeros_like(direction), where=direction != 0)


def _court_lines(x, y):
    x, y = np.abs(x), np.abs(y)
    half_line = 0.025
    baseline_half_width = 0.05
    sidelines = (
        ((np.abs(x - DOUBLES_HALF_WIDTH) <= half_line)
         | (np.abs(x - SINGLES_HALF_WIDTH) <= half_line))
        & (y <= HALF_LENGTH + baseline_half_width)
    )
    baselines = (
        (np.abs(y - HALF_LENGTH) <= baseline_half_width) & (x <= DOUBLES_HALF_WIDTH + half_line)
    )
    service_lines = (np.abs(y - SERVICE_LINE_Y) <= half_line) & (x <= SINGLES_HALF_WIDTH)
    centre_line = (x <= half_line) & (y <= SERVICE_LINE_Y)
    centre_marks = (x <= half_line) & (y >= HALF_LENGTH - 0.10) & (y <= HALF_LENGTH)
    return sidelines | baselines | service_lines | centre_line | centre_marks


def _post_depth(origin, rays, x):
    dx, dy, dz = np.moveaxis(rays, -1, 0)
    ox, oy, oz = origin - [x, 0, 0]
    horizontal_sq = dx**2 + dy**2
    discriminant = horizontal_sq * _POST_RADIUS**2 - (ox * dy - oy * dx)**2
    root = np.sqrt(np.maximum(discriminant, 0))
    along = -ox * dx - oy * dy
    depth = np.full(dx.shape, np.inf)
    for numerator in (along - root, along + root):
        side = _plane_depth(numerator, horizontal_sq)
        z = oz + side * dz
        hit = (discriminant >= 0) & (side > 0) & (z >= 0) & (z <= NET_HEIGHT_POST)
        np.minimum(depth, side, out=depth, where=hit)
    for z in (0.0, NET_HEIGHT_POST):
        cap = _plane_depth(z - oz, dz)
        hit = (cap > 0) & ((ox + cap * dx)**2 + (oy + cap * dy)**2 <= _POST_RADIUS**2)
        np.minimum(depth, cap, out=depth, where=hit)
    return depth


def _post_sample_bounds(cam, x, u, v):
    """Find the subpixel rows and columns that can see a post at x metres."""
    half_height = NET_HEIGHT_POST / 2
    corners = [x, 0, half_height] + _BOX_SIGNS * [_POST_RADIUS, _POST_RADIUS, half_height]
    if np.any(corners @ cam.R[2] + cam.t[2] <= 0):
        return np.s_[:, :]
    projected = cam.project(corners)
    lower, upper = projected.min(axis=0), projected.max(axis=0)
    # Pad by one grid sample to keep tangencies on the projected bounds.
    left, right = np.searchsorted(u, [lower[0], upper[0]])
    top, bottom = np.searchsorted(v, [lower[1], upper[1]])
    return np.s_[max(top - 1, 0):bottom + 1, max(left - 1, 0):right + 1]


def render_background(cam, rng=None):
    """Return area-averaged uint8 RGB and pixel-centre camera-Z depth in metres."""
    size = _BACKGROUND_GRID
    offsets = _subpixel_offsets(size)
    u = (np.arange(cam.width)[:, None] + offsets).ravel()
    v = (np.arange(cam.height)[:, None] + offsets).ravel()
    sample_shape = (cam.height, size, cam.width, size)
    pixels = np.ones((v.size, u.size, 3))
    pixels[..., 0] = u
    pixels[..., 1] = v[:, None]
    rays = pixels @ np.linalg.inv(cam.K).T
    del pixels
    rays /= rays[..., 2, None]
    rays = rays @ cam.R
    origin = cam.center()
    dx, dy, dz = np.moveaxis(rays, -1, 0)
    depth = np.full(dx.shape, np.inf)
    rgb = np.empty((*dx.shape, 3), dtype=np.uint8)
    rgb[:] = SKY_COLOR

    ground_z = _plane_depth(-origin[2], dz)
    ground = (dz < 0) & (ground_z > 0)
    depth[ground] = ground_z[ground]
    x = origin[0] + ground_z[ground] * dx[ground]
    y = origin[1] + ground_z[ground] * dy[ground]
    court = (np.abs(x) <= DOUBLES_HALF_WIDTH + 2) & (np.abs(y) <= HALF_LENGTH + 3)
    ground_rgb = np.where(court[:, None], COURT_COLOR, SURROUND_COLOR)
    ground_rgb[_court_lines(x, y)] = LINE_COLOR
    if rng is not None:
        ground_samples = ground.reshape(sample_shape)
        centre_ground = ground_samples[:, size // 2, :, size // 2]
        edge_ground = ground_samples.any(axis=(1, 3)) & ~centre_ground
        noise = np.zeros((cam.height, cam.width), dtype=np.int16)
        noise[centre_ground] = rng.integers(-8, 9, size=np.count_nonzero(centre_ground))
        noise[edge_ground] = rng.integers(-8, 9, size=np.count_nonzero(edge_ground))
        sample_noise = noise.repeat(size, axis=0).repeat(size, axis=1)
        ground_rgb = np.clip(ground_rgb + sample_noise[ground, None], 0, 255)
    rgb[ground] = ground_rgb

    for x in (-NET_POST_X, NET_POST_X):
        bounds = _post_sample_bounds(cam, x, u, v)
        post_z = _post_depth(origin, rays[bounds], x)
        visible = post_z < depth[bounds]
        rgb[bounds][visible] = NET_COLOR
        depth[bounds][visible] = post_z[visible]

    net_z = _plane_depth(-origin[1], dy)
    x = origin[0] + net_z * dx
    z = origin[2] + net_z * dz
    top = net_height(x)
    net = (net_z > 0) & (net_z < depth) & (np.abs(x) <= NET_POST_X) & (z >= 0) & (z <= top)
    tape = net & (z >= top - _NET_TAPE_HEIGHT)
    body = net & ~tape
    rgb[body] = (rgb[body].astype(np.uint16) + NET_COLOR) // 2
    rgb[tape] = LINE_COLOR
    depth[net] = net_z[net]

    totals = rgb.reshape((*sample_shape, 3)).sum(axis=(1, 3), dtype=np.uint16)
    samples = size**2
    centre_depth = depth.reshape(sample_shape)[:, size // 2, :, size // 2]
    return ((totals + samples // 2) // samples).astype(np.uint8), centre_depth.astype(np.float32)


def player_positions(rally):
    """Return near and far foot positions in metres at each rally sample time in seconds."""
    paths = []
    for side in (-1, 1):
        hits = sorted(
            (event for event in rally.events if event.kind == "hit" and side * event.xyz[1] > 0),
            key=lambda event: event.time,
        )
        feet = np.zeros((len(rally.t), 3))
        if hits:
            times = [hit.time for hit in hits]
            for axis in (0, 1):
                feet[:, axis] = np.interp(rally.t, times, [hit.xyz[axis] for hit in hits])
        else:
            feet[:, 1] = side * (HALF_LENGTH + 1)
        paths.append(feet)
    return tuple(paths)


def _pixel_bounds(cam, lower, upper):
    left, top = np.ceil(np.maximum(lower, (0, 0)))
    right, bottom = np.floor(np.minimum(upper, (cam.width - 1, cam.height - 1)))
    if left > right or top > bottom:
        return None
    return slice(int(top), int(bottom) + 1), slice(int(left), int(right) + 1)


def _box_depth(origin, rays, lower, upper):
    parallel = rays == 0
    entry = np.divide(lower - origin, rays, out=np.full_like(rays, -np.inf), where=~parallel)
    exit_ = np.divide(upper - origin, rays, out=np.full_like(rays, np.inf), where=~parallel)
    outside = np.any(parallel & ((origin < lower) | (origin > upper)), axis=-1)
    near = np.max(np.minimum(entry, exit_), axis=-1)
    far = np.min(np.maximum(entry, exit_), axis=-1)
    return np.where(~outside & (near <= far) & (far > 0), np.where(near > 0, near, far), np.inf)


def _draw_player(cam, inverse_intrinsics, origin, rgb, depth, feet, color):
    centre = np.asarray(feet, dtype=float) + [0, 0, _PLAYER_HALF_SIZE[2]]
    corners = centre + _BOX_SIGNS * _PLAYER_HALF_SIZE
    camera_z = corners @ cam.R[2] + cam.t[2]
    if np.all(camera_z <= 0):
        return
    if np.any(camera_z <= 0):
        # A box crossing the camera plane may project past the image edges.
        bounds = slice(0, cam.height), slice(0, cam.width)
    else:
        uv = cam.project(corners)
        bounds = _pixel_bounds(cam, uv.min(axis=0), uv.max(axis=0))
    if bounds is not None:
        rays = _pixel_rays(inverse_intrinsics, *bounds) @ cam.R
        box_z = _box_depth(origin, rays, centre - _PLAYER_HALF_SIZE, centre + _PLAYER_HALF_SIZE)
        visible = box_z < depth[bounds]
        rgb[bounds][visible] = color
        depth[bounds][visible] = box_z[visible]


def _ball_depth(rays, centre):
    # The cross product gives the distance to the ray without subtracting
    # squared distances of the order of the camera-to-ball distance.
    ray_sq = np.sum(rays**2, axis=-1)
    cross_sq = np.sum(np.cross(rays, centre)**2, axis=-1)
    discriminant = ray_sq * BALL_RADIUS**2 - cross_sq
    along = np.sum(rays * centre, axis=-1)
    root = np.sqrt(np.maximum(discriminant, 0))
    front = (along - root) / ray_sq
    back = (along + root) / ray_sq
    return np.where((discriminant >= 0) & (back > 0), np.where(front > 0, front, back), np.inf)


def _ball_surface_depth(inverse_intrinsics, centre, u, v, radial_fraction_sq):
    """Return front-surface camera-Z in metres at image coordinates in pixels."""
    pixels = np.stack((u, v, np.ones_like(u)), axis=-1)
    rays = pixels @ inverse_intrinsics.T
    rays /= rays[..., 2, None]
    depth = _ball_depth(rays, centre)
    # The coverage disc is circular even when the exact sphere projection is not.
    disc_depth = centre[2] - BALL_RADIUS * np.sqrt(np.maximum(1 - radial_fraction_sq, 0))
    return np.where(np.isfinite(depth), depth, np.maximum(disc_depth, 0))


def _behind_net_tape(origin, positions):
    # Test the continuous centre ray of each exposure sample so that a
    # tape-occluded ball stays hidden at the top edge of the rasterized net.
    fraction = _plane_depth(-origin[1], positions[:, 1] - origin[1])
    x = origin[0] + fraction * (positions[:, 0] - origin[0])
    z = origin[2] + fraction * (positions[:, 2] - origin[2])
    top = net_height(x)
    return (
        (fraction > 0) & (fraction < 1) & (np.abs(x) <= NET_POST_X)
        & (z >= top - _NET_TAPE_HEIGHT) & (z <= top)
    )


def _draw_ball(cam, inverse_intrinsics, origin, rgb, depth, positions):
    """Blend exposed ball positions in metres and write sharp camera-Z depth in metres."""
    camera_points = positions @ cam.R.T + cam.t
    centres = cam.project(positions)
    radii = np.divide(
        cam.K[0, 0] * BALL_RADIUS, camera_points[:, 2],
        out=np.zeros(len(positions)), where=camera_points[:, 2] > 0,
    )
    valid = (
        np.isfinite(centres).all(axis=1) & (camera_points[:, 2] > 0)
        & ~_behind_net_tape(origin, positions)
    )
    if not np.any(valid):
        return
    # Include pixels whose centres lie outside the disc but whose areas overlap it.
    padding = radii[valid, None] + 0.5
    lower = centres[valid] - padding
    upper = centres[valid] + padding
    bounds = _pixel_bounds(cam, lower.min(axis=0), upper.max(axis=0))
    if bounds is None:
        return

    rows, columns = bounds
    coverage = np.zeros((rows.stop - rows.start, columns.stop - columns.start), dtype=np.uint8)
    offsets = _subpixel_offsets(_BALL_GRID)
    sample_u, sample_v = (a.ravel() for a in np.meshgrid(offsets, offsets))
    # Use a different position within each subpixel cell at each exposure time.
    # For a stationary ball, the nine grids interleave into one finer grid.
    phases = _subpixel_offsets(3) / _BALL_GRID
    phase_u, phase_v = (a.ravel() for a in np.meshgrid(phases, phases))
    samples = _BALL_GRID**2
    sharp = _EXPOSURE_SAMPLES // 2
    sharp_hit = None
    for i in np.flatnonzero(valid):
        uv, radius = centres[i], radii[i]
        padding = radius + 0.5
        disc_bounds = _pixel_bounds(cam, uv - padding, uv + padding)
        if disc_bounds is None:
            continue
        v, u = disc_bounds
        pixel_u = np.arange(u.start, u.stop)
        pixel_v = np.arange(v.start, v.stop)
        sub_u = pixel_u[:, None] + sample_u + phase_u[i]
        sub_v = pixel_v[:, None] + sample_v + phase_v[i]
        distance_sq = (sub_u - uv[0])**2 + (sub_v[:, None] - uv[1])**2
        scene_z = depth[disc_bounds]
        centre = camera_points[i]
        visible = (distance_sq <= radius**2) & (scene_z[..., None] > centre[2] - BALL_RADIUS)
        # Exact sphere intersections are only needed where scene and ball depths overlap.
        test_v, test_u, test_s = np.nonzero(
            visible & (scene_z[..., None] <= centre[2] + BALL_RADIUS),
        )
        if test_v.size:
            sub_z = _ball_surface_depth(
                inverse_intrinsics, centre, sub_u[test_u, test_s], sub_v[test_v, test_s],
                distance_sq[test_v, test_u, test_s] / radius**2,
            )
            visible[test_v, test_u, test_s] = sub_z < scene_z[test_v, test_u]
        counts = np.count_nonzero(visible, axis=-1).astype(np.uint8)
        local_rows = slice(v.start - rows.start, v.stop - rows.start)
        local_columns = slice(u.start - columns.start, u.stop - columns.start)
        coverage[local_rows, local_columns] += counts
        if i == sharp:
            centre_u, centre_v = np.rint(uv).astype(int)
            selected = counts >= (samples + 1) // 2
            if u.start <= centre_u < u.stop and v.start <= centre_v < v.stop:
                selected[centre_v - v.start, centre_u - u.start] = True
            rr, cc = np.nonzero(selected)
            sharp_u, sharp_v = pixel_u[cc], pixel_v[rr]
            fraction_sq = ((sharp_u - uv[0])**2 + (sharp_v - uv[1])**2) / radius**2
            # For a rounded centre outside the disc, use the projected centre depth.
            fraction_sq[(sharp_u == centre_u) & (sharp_v == centre_v)] = 0
            surface_z = _ball_surface_depth(
                inverse_intrinsics, centre, sharp_u, sharp_v, fraction_sq,
            )
            if test_v.size:
                # A foreground edge can obscure the centre ray of a mostly visible pixel.
                sample_depth = np.full(counts.shape, np.inf)
                np.minimum.at(sample_depth, (test_v, test_u), sub_z)
                use_sample = (surface_z >= scene_z[rr, cc]) & (counts[rr, cc] > samples // 2)
                surface_z[use_sample] = sample_depth[rr[use_sample], cc[use_sample]]
            nearer = surface_z < scene_z[rr, cc]
            sharp_hit = sharp_v[nearer], sharp_u[nearer], surface_z[nearer]

    alpha = coverage[..., None].astype(np.uint16)
    total = _EXPOSURE_SAMPLES * samples
    rgb[bounds] = ((rgb[bounds] * (total - alpha)
                   + np.asarray(BALL_COLOR, dtype=np.uint16) * alpha)
                  + total // 2) // total
    # All exposure samples test against the static scene and player depths.
    if sharp_hit is not None:
        sharp_v, sharp_u, sharp_z = sharp_hit
        depth[sharp_v, sharp_u] = sharp_z


def render_frame(cam, background, ball_xyz, ball_vel, fps, players=None, shutter=0.5):
    """Render RGB and camera-Z depth in metres with positions in m and velocities in m/s.

    Frame rate is in Hz. Shutter is the exposed fraction of a frame interval.
    """
    rgb, depth = (layer.copy() for layer in background)
    inverse_intrinsics = np.linalg.inv(cam.K)
    origin = cam.center()
    if players is not None:
        for feet, color in zip(players, ((200, 60, 60), (230, 230, 230))):
            _draw_player(cam, inverse_intrinsics, origin, rgb, depth, feet, color)

    ball = np.asarray(ball_xyz)
    if np.all(np.isfinite(ball)) and ball @ cam.R[2] + cam.t[2] > 0:
        half_exposure = shutter / (2 * fps)
        offsets = np.linspace(-half_exposure, half_exposure, _EXPOSURE_SAMPLES)
        positions = ball + offsets[:, None] * np.asarray(ball_vel)
        positions[_EXPOSURE_SAMPLES // 2] = ball
        _draw_ball(cam, inverse_intrinsics, origin, rgb, depth, positions)
    return rgb, depth


def render_rally(rally, cam, out_dir, rng=None, players=True, shutter=0.5):
    """Write MP4 at rally.fps Hz and float16 camera-Z depths in metres.

    Return the output paths and frame count. Video dimensions must be even.
    """
    import cv2

    if cam.width % 2 or cam.height % 2:
        raise ValueError("MP4 dimensions must be even to keep video and depth pixels aligned")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    video_path, depth_path = out_dir / "video.mp4", out_dir / "depth.npz"
    background = render_background(cam, rng)
    feet = player_positions(rally) if players else None
    frames = len(rally.xyz)
    writer = cv2.VideoWriter(
        str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), rally.fps, (cam.width, cam.height),
    )
    try:
        if not writer.isOpened():
            raise OSError(f"Could not open video writer for {video_path}")
        # Stream one NPY array into the NPZ archive to bound memory by the frame size.
        with ZipFile(depth_path, "w") as archive, archive.open("depth.npy", "w", force_zip64=True) as output:
            dtype = np.dtype(np.float16)
            np.lib.format.write_array_header_2_0(output, {
                "descr": dtype.str,
                "fortran_order": False,
                "shape": (frames, cam.height, cam.width),
            })
            for i, (xyz, vel) in enumerate(zip(rally.xyz, rally.vel)):
                frame_players = (feet[0][i], feet[1][i]) if feet is not None else None
                rgb, depth = render_frame(cam, background, xyz, vel, rally.fps, frame_players, shutter)
                writer.write(np.ascontiguousarray(rgb[..., ::-1]))
                # Ground rays near the horizon can exceed the float16 range.
                with np.errstate(over="ignore"):
                    output.write(depth.astype(dtype).tobytes())
    finally:
        writer.release()
    return {"video": video_path, "depth": depth_path, "frames": frames}


def _main():
    parser = argparse.ArgumentParser(description="Render a saved tennis rally to video and depth.")
    parser.add_argument("--rally", required=True, type=Path, help="Rally NPZ from tennis3d.dataset.")
    parser.add_argument("--out", required=True, type=Path, help="Output directory.")
    args = parser.parse_args()

    data = load_rally(args.rally)
    width, height = map(int, data["img_size"])
    cam = Camera(data["K"], data["R"], data["t_cam"], width, height)
    fps, times, xyz = float(data["fps"]), data["t"], data["xyz_gt"]
    vel = np.gradient(xyz, 1 / fps, axis=0) if len(xyz) > 1 else np.zeros_like(xyz)
    events = [
        Event(str(kind), float(time), int(frame), point, None if call == -1 else bool(call))
        for kind, time, frame, point, call in zip(
            data["event_kind"], data["event_time"], data["event_frame"], data["event_xyz"],
            data["event_is_in"],
        )
    ]
    rally = Rally(fps, times, xyz, vel, np.zeros_like(xyz), events, [])
    render_rally(rally, cam, args.out)


if __name__ == "__main__":
    _main()
