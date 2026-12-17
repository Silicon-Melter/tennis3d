"""Recover metric ball trajectories by shooting against a monocular 2D track.

A calibrated camera alone leaves depth ambiguous. Gravity supplies a metric
scale, and ground contacts constrain the trajectory to a known plane. The
batch fit is the nonlinear motion-model counterpart of a Kalman smoother.
"""

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares

from .calib import calibrate
from .camera import Camera
from .court import is_in
from .physics import G, BallParams, _interpolate, bounce, simulate_flight


@dataclass
class ShotFit:
    """Hit/contact times in seconds, positions in m, velocity in m/s, spin in rad/s."""

    t_hit: float
    pos0: np.ndarray
    vel0: np.ndarray
    spin: np.ndarray
    bounce_time: float
    bounce_xyz: np.ndarray
    rms_px: float
    n_obs: int


@dataclass
class FitResult:
    """Frame positions in metres, per-shot fits, and a detection-inlier mask."""

    xyz: np.ndarray
    shots: list[ShotFit]
    inlier: np.ndarray
    _contacts: list = field(default_factory=list, init=False, repr=False)


def _trajectory(state, times, end, params, dt):
    """Sample the simulator's piecewise flights and collect contact states."""
    hit = state[0]
    pos, vel, spin = state[1:4], state[4:7], state[7:]
    samples = np.empty((len(times), 3))
    contacts = []
    start = hit
    first = 0
    while True:
        local, positions, velocities = simulate_flight(
            pos, vel, spin, params, dt=dt, t_max=max(end - start, 0.0),
        )
        stop = start + local[-1]
        landed = positions[-1, 2] == params.radius and velocities[-1, 2] <= 0
        last = np.searchsorted(times, stop, side="right") if landed else len(times)
        if last > first:
            if len(local) == 1:
                samples[first:last] = positions[0]
            else:
                queries = times[first:last] - start
                right = np.clip(np.searchsorted(local, queries, side="right"), 1, len(local) - 1)
                left = right - 1
                h = local[right] - local[left]
                fraction = (queries - local[left]) / h
                samples[first:last], _ = _interpolate(
                    positions[left], velocities[left], positions[right], velocities[right],
                    h[:, None], fraction[:, None],
                )
        if not landed:
            break
        pos = positions[-1]
        contacts.append((stop, pos))
        vel, spin = bounce(velocities[-1], spin, params)
        if stop >= end or vel[2] <= 1e-6 or stop <= start:
            samples[last:] = pos
            break
        first, start = last, stop
    return samples, contacts


def _on_plane(origin, ray, z):
    if abs(ray[2]) < 1e-8:
        return None
    distance = (z - origin[2]) / ray[2]
    return origin + distance * ray if distance > 0 else None


def _track_deviation(times, pixels):
    """Return local straight-line errors and a pixel allowance for fast motion."""
    indices = np.arange(len(times))
    left = np.clip(indices - 1, 0, len(times) - 3)
    right = np.clip(indices + 1, 2, len(times) - 1)
    left[0], right[0] = 1, 2
    left[-1], right[-1] = len(times) - 3, len(times) - 2
    fraction = (times - times[left]) / (times[right] - times[left])
    delta = pixels[right] - pixels[left]
    linear = pixels[left] + fraction[:, None] * delta
    return np.linalg.norm(pixels - linear, axis=1), np.linalg.norm(delta, axis=1)


def _track_seeds(times, pixels):
    # Isolated large jumps are poor kink candidates. Keep the observations
    # themselves for the robust fit.
    error, separation = _track_deviation(times, pixels)
    clean = error <= 16 + separation
    if clean.sum() < 5:
        clean[:] = True
    times, pixels = times[clean], pixels[clean]
    scores = np.full(len(times), -np.inf)
    for i in range(2, len(times) - 2):
        left = (pixels[i] - pixels[i - 2]) / (times[i] - times[i - 2])
        right = (pixels[i + 2] - pixels[i]) / (times[i + 2] - times[i])
        speed = np.linalg.norm(left) + np.linalg.norm(right)
        if speed:
            scores[i] = np.linalg.norm(left - right) / np.sqrt(speed)
    candidates = []
    for i in np.argsort(scores)[::-1]:
        if not np.isfinite(scores[i]):
            break
        if times[i] - times[0] < 0.13:
            continue
        if all(abs(times[i] - times[j]) > 0.12 for j in candidates):
            candidates.append(i)
            if len(candidates) == 2:
                break
    return times, pixels, candidates


def _ballistic_seed(hit, times, pixels, cam):
    # Eliminate each unknown ray depth to obtain a linear gravity-only fit.
    # This seed also works for shots without a visible bounce.
    t = times - hit
    normalized = np.linalg.solve(cam.K, np.column_stack((pixels, np.ones(len(t)))).T).T
    equations = cam.R[:2] - normalized[:, :2, None] * cam.R[2]
    gravity = np.array([0, 0, -G / 2]) * t[:, None]**2
    rhs = normalized[:, :2] * cam.t[2] - cam.t[:2] - np.einsum(
        "nij,nj->ni", equations, gravity,
    )
    design = np.concatenate((equations, equations * t[:, None, None]), axis=2)
    state = np.linalg.lstsq(design.reshape(-1, 6), rhs.ravel(), rcond=None)[0]
    return np.r_[hit, state, np.zeros(3)]


def _initial_states(hit, times, pixels, cam, params, previous):
    times, pixels, candidates = _track_seeds(times, pixels)
    origin, rays = cam.ray(pixels)
    for i in candidates:
        landing = _on_plane(origin, rays[i], params.radius)
        if landing is None:
            continue
        heights = [1.0, 0.4]
        if previous is not None:
            heights.insert(0, max(previous[2], params.radius + 0.05))
        for height in heights:
            launch = _on_plane(origin, rays[0], height)
            if launch is None:
                continue
            duration = times[i] - times[0]
            vel = (landing - launch) / duration
            vel[2] += G * duration / 2
            spin = np.zeros(3)
            # Correct the drag-free seed so its first contact is near the
            # candidate kink, even for low, fast shots with a short rebound.
            for _ in range(4):
                if np.linalg.norm(vel) > 200:
                    break
                _, xyz, _ = simulate_flight(
                    launch, vel, spin, params, dt=0.008, t_max=duration, stop_at_ground=False,
                )
                vel += 1.2 * (landing - xyz[-1]) / duration
            if np.linalg.norm(vel) <= 200:
                pos = launch - (times[0] - hit) * vel
                yield np.r_[hit, pos, vel, spin]
    prefix = candidates[0] + 1 if candidates and candidates[0] >= 5 else len(times)
    yield _ballistic_seed(hit, times[:prefix], pixels[:prefix], cam)


def _empty_shot(n_obs):
    return ShotFit(
        np.nan, np.full(3, np.nan), np.full(3, np.nan), np.full(3, np.nan),
        np.nan, np.full(3, np.nan), np.nan, n_obs,
    )


def _soft_l1(squared):
    root = np.sqrt(1 + squared)
    return np.array([2 * squared / (root + 1), 1 / root, -0.5 / root**3])


def _terminal_sample(position, contacts, time, half_frame, cam, pixel=None):
    if len(contacts) < 2:
        return position
    contact_time, contact = contacts[-1]
    if not time - half_frame <= contact_time <= time:
        return position
    if pixel is None:
        return contact
    # The rally sampler can store its terminal contact at the nearest frame.
    projected = cam.project(np.vstack((position, contact)))
    physical_error, contact_error = np.linalg.norm(projected - pixel, axis=1)
    return contact if contact_error + 1e-6 < physical_error else position


def _fit_shot(times, pixels, conf, hit, cam, params, previous, terminal):
    end = times[-1]
    limits = np.repeat([200.0, 4000.0], 3)
    lower = np.r_[hit - 0.03, -np.inf, -np.inf, params.radius, -limits]
    upper = np.r_[hit + 0.03, np.full(3, np.inf), limits]
    scale = np.array([0.02, 2, 5, 1, 5, 20, 5, 150, 150, 150])

    if previous is not None:
        prior_uv = cam.project(previous[None, :])[0]
        near_hit = times <= hit + 0.075
        if not np.any(np.linalg.norm(pixels[near_hit] - prior_uv, axis=1) < 35):
            previous = None

    # Isolated spikes have little bearing on the initial shooting fit. The
    # final inlier decision still uses the model's unweighted pixel residuals.
    deviation, span = _track_deviation(times, pixels)
    preweight = np.minimum(1.0, (16 + span) / np.maximum(deviation, 1))
    noise = np.quantile(deviation[1:-1], 0.35)

    def errors(state, query, target, dt):
        horizon = end + terminal
        xyz, contacts = _trajectory(state, query, horizon, params, dt)
        if terminal and query[-1] == end:
            xyz[-1] = _terminal_sample(xyz[-1], contacts, end, terminal, cam, target[-1])
        camera_xyz = xyz @ cam.R.T + cam.t
        depth = camera_xyz[:, 2:]
        # A finite depth penalty keeps rejected trial states usable by SciPy.
        projected = (camera_xyz[:, :2] @ cam.K[:2, :2].T
                     / np.maximum(depth, 0.001) + cam.K[:2, 2])
        return projected - target + np.minimum(depth - 0.001, 0) * 1000

    def solve(start, mask, dt, budget, tolerance, coarse=False, height=None):
        query, target = times[mask], pixels[mask]
        weights = np.sqrt((conf * preweight**2 if coarse else conf)[mask, None])

        def residual(state):
            # Choosing a launch time along the same flight is a gauge freedom.
            # The audio prior selects a point on that flight.
            track = (errors(state, query, target, dt) * weights).ravel()
            audio = (state[0] - hit) / 0.015
            if previous is not None and (coarse or noise > 0.65):
                at_audio = state[1:4] + (hit - state[0]) * state[4:7]
                return np.r_[track, audio, 1.5 * (at_audio - previous)]
            return np.r_[track, audio]

        lo, hi = lower.copy(), upper.copy()
        if height is not None:
            lo[3], hi[3] = height - 1e-5, height + 1e-5
        return least_squares(
            residual, start, bounds=(lo, hi), x_scale=scale,
            loss=_soft_l1, f_scale=2, max_nfev=budget,
            ftol=tolerance, xtol=tolerance, gtol=tolerance, diff_step=1e-5,
        )

    coarse_mask = np.ones(len(times), dtype=bool)
    if terminal and len(times) > 6 and end - hit > 1:
        coarse_mask[-1] = False
    coarse_dt = 0.004
    starts = []
    for state in _initial_states(hit, times, pixels, cam, params, previous):
        state = np.clip(state, lower, upper)
        residual = errors(state, times, pixels, coarse_dt)
        cost = np.sum(np.sqrt(1 + (conf * preweight**2)[coarse_mask, None]
                              * (residual[coarse_mask] / 2)**2) - 1)
        starts.append((cost, state))
    starts.sort(key=lambda item: item[0])
    best = None
    for _, state in starts[:4]:
        fitted = solve(state, coarse_mask, coarse_dt, 30, 1e-7, coarse=True)
        if best is None or fitted.cost < best.cost:
            best = fitted
        residual = np.linalg.norm(
            errors(best.x, times[coarse_mask], pixels[coarse_mask], coarse_dt), axis=1,
        )
        if (np.median(residual) < max(0.09, 0.9 * noise)
                and np.quantile(residual, 0.75) < max(0.25, 2.5 * noise)):
            break

    dt = 0.002
    state = best.x
    residual = np.linalg.norm(errors(state, times, pixels, dt), axis=1)
    _, contacts = _trajectory(state, times[:0], end, params, dt)
    if not contacts and noise < 0.35 and 1e-5 < np.median(residual) < 0.18:
        # Short flights can have nearly indistinguishable reprojections at
        # several depths. Explore other depths before releasing all variables.
        center = cam.center()
        for height in (1.0, 1.3, 1.6):
            if height <= params.radius or abs(state[3] - center[2]) < 1e-5:
                continue
            ratio = (height - center[2]) / (state[3] - center[2])
            if ratio <= 0:
                continue
            start = state.copy()
            start[1:4] = center + ratio * (state[1:4] - center)
            start[4:7] *= ratio
            start[7:] = 0
            start = np.clip(start, lower, upper)
            profiled = solve(start, coarse_mask, coarse_dt, 24, 1e-8, height=height)
            fitted = solve(profiled.x, coarse_mask, coarse_dt, 55, 1e-10)
            if fitted.cost < best.cost:
                best = fitted
            if best.cost < 1e-14:
                break
        state = best.x
    mask = np.linalg.norm(errors(state, times, pixels, dt), axis=1) <= 8
    while mask.sum() >= 6:
        state = solve(state, mask, dt, 65, 1e-10).x
        residual = np.linalg.norm(errors(state, times, pixels, dt), axis=1)
        keep = mask & (residual <= 8)
        if np.array_equal(mask, keep):
            return state, mask, float(np.sqrt(np.mean(residual[mask]**2)))
        mask = keep
    return None, mask, np.nan


def fit_rally(uv, conf, cam: Camera, fps: float, hit_times, params: BallParams | None = None) -> FitResult:
    """Fit ball positions in metres from detections in pixels and hit times in seconds.

    Frame i is sampled at i / fps seconds. Audio hit times partition the input
    frames and constrain each fitted launch time to within 30 milliseconds.
    """
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be positive and finite")
    params = BallParams() if params is None else params
    uv, conf = np.asarray(uv, dtype=float), np.asarray(conf, dtype=float)
    hits = np.sort(np.asarray(hit_times, dtype=float))
    if not np.isfinite(hits).all():
        raise ValueError("hit times must be finite")
    times = np.arange(len(uv)) / fps
    result = FitResult(np.full((len(times), 3), np.nan), [], np.zeros(len(times), dtype=bool))
    observed = np.isfinite(uv).all(axis=1) & np.isfinite(conf) & (conf > 0)
    edges = np.searchsorted(times, hits)
    previous = None
    ends = np.r_[hits[1:], max(len(times) - 0.5, 0) / fps]
    stops = np.r_[edges[1:], len(times)]
    for hit, end, first, last in zip(hits, ends, edges, stops):
        indices = np.flatnonzero(observed[first:last]) + first
        if len(indices) < 6:
            previous = None
            result.shots.append(_empty_shot(len(indices)))
            continue
        final = len(result.shots) == len(hits) - 1
        terminal = 0.5 / fps if final and indices[-1] == len(times) - 1 else 0.0
        state, mask, rms = _fit_shot(
            times[indices], uv[indices], conf[indices], hit, cam, params, previous, terminal,
        )
        n_obs = int(mask.sum())
        if state is None:
            previous = None
            result.shots.append(_empty_shot(n_obs))
            continue
        queries = times[first:last]
        if not final:
            queries = np.r_[queries, end]
        xyz, contacts = _trajectory(state, queries, end, params, 0.002)
        if not final:
            previous = xyz[-1]
            xyz = xyz[:-1]
        else:
            xyz[-1] = _terminal_sample(
                xyz[-1], contacts, queries[-1], 0.5 / fps, cam,
                uv[-1] if observed[-1] else None,
            )
        if not result.shots:
            xyz[times[first:last] < state[0] - 1e-7] = np.nan
        result.xyz[first:last] = xyz
        result.inlier[indices[mask]] = True
        contacts = [(time, pos) for time, pos in contacts if time < end]
        result._contacts.extend(contacts)
        bounce_time, bounce_xyz = contacts[0] if contacts else (np.nan, np.full(3, np.nan))
        result.shots.append(ShotFit(
            float(state[0]), state[1:4], state[4:7], state[7:], float(bounce_time),
            bounce_xyz, rms, n_obs,
        ))
    return result


def reconstruct(uv, conf, cam_or_kp, fps, events=None, *, img_size=None,
                net_kp_uv=None, hit_times=None) -> np.ndarray:
    """Return metric frame positions using a Camera or court keypoints in pixels."""
    if isinstance(cam_or_kp, Camera):
        cam = cam_or_kp
    else:
        if img_size is None:
            raise ValueError("img_size (width, height) is required with court keypoints")
        cam = calibrate(cam_or_kp, *img_size, net_kp_uv)
    if hit_times is None:
        hit_times = []
        if events is not None:
            for event in events:
                kind, time = (event["kind"], event["time"]) if isinstance(event, dict) else (
                    event.kind, event.time,
                )
                if kind == "hit":
                    hit_times.append(time)
    return fit_rally(uv, conf, cam, fps, hit_times).xyz


def fitted_bounces(result: FitResult) -> np.ndarray:
    """Return all ground contacts as (x, y) in metres, in time order."""
    contacts = result._contacts or [
        (shot.bounce_time, shot.bounce_xyz) for shot in result.shots
        if np.isfinite(shot.bounce_time)
    ]
    return np.array([pos[:2] for _, pos in sorted(contacts, key=lambda item: item[0])]).reshape(-1, 2)


def fitted_calls(result: FitResult) -> list[bool]:
    """Return first-bounce singles calls, with False for shots without a bounce."""
    return [
        bool(np.isfinite(shot.bounce_time)) and is_in(shot.bounce_xyz[:2], -np.sign(shot.pos0[1]))
        for shot in result.shots
    ]
