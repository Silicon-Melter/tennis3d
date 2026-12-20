"""Recover metric ball trajectories by shooting against a monocular 2D track.

A calibrated camera alone leaves depth ambiguous. Gravity supplies a metric
scale, and ground contacts constrain the trajectory to a known plane. The
batch fit is the nonlinear motion-model counterpart of a Kalman smoother.
"""

from dataclasses import dataclass, field
from functools import cache

import numpy as np
from scipy.optimize import least_squares

from .calib import calibrate
from .camera import Camera
from .court import is_in
from .physics import G, BallParams, _interpolate, bounce, simulate_flight


FIT_STATS = {"guided": 0, "fallback": 0}
_VELOCITY_LIMIT = 200.0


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


def _trajectory(state, times, end, params, dt, *, stop_at_second_contact=False,
                stop_at_ground=True):
    """Sample piecewise flights, optionally ending play after one rebound."""
    hit = state[0]
    pos, vel, spin = state[1:4], state[4:7], state[7:]
    samples = np.empty((len(times), 3))
    contacts = []
    start = hit
    first = 0
    while True:
        local, positions, velocities = simulate_flight(
            pos, vel, spin, params, dt=dt, t_max=max(end - start, 0.0),
            stop_at_ground=stop_at_ground,
        )
        stop = start + local[-1]
        landed = stop_at_ground and positions[-1, 2] == params.radius and velocities[-1, 2] <= 0
        last = np.searchsorted(times, stop, side="right") if landed else len(times)
        if last > first:
            if local[0] == local[-1]:
                samples[first:last] = positions[0]
            else:
                queries = times[first:last] - start
                # A ground event can round to the time of the preceding
                # step. Keep the positive-length interval for interpolation.
                last_step = np.searchsorted(local, local[-1], side="left")
                right = np.clip(np.searchsorted(local, queries, side="right"), 1, last_step)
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
        if stop >= end or stop <= start or (stop_at_second_contact and len(contacts) == 2):
            samples[last:] = pos
            break
        vel, spin = bounce(velocities[-1], spin, params)
        if vel[2] <= 1e-6:
            samples[last:] = pos
            break
        first, start = last, stop
    return samples, contacts


def _on_plane(origin, ray, z):
    if abs(ray[2]) < 1e-8:
        return None
    distance = (z - origin[2]) / ray[2]
    return origin + distance * ray if distance > 0 else None


def pixel_noise(uv, fps: float) -> float:
    """Estimate per-axis Gaussian noise in pixels from an (N, 2) pixel track.

    Frames are uniformly sampled at fps frames per second. Missing rows may
    contain NaNs. Return NaN if no seven consecutive frames are finite.
    """
    uv = np.asarray(uv, dtype=float)
    if len(uv) < 7:
        return float("nan")
    windows = np.lib.stride_tricks.sliding_window_view(uv, 7, axis=0)
    finite = np.isfinite(windows).all(axis=(1, 2))
    if not finite.any():
        return float("nan")

    # A common time step of 1/fps leaves the quadratic fit weights unchanged.
    # Subtract the fitted center value from the observed center. The center
    # leverage is 7/21, so the residual variance is (1 - 7/21) times noise variance.
    weights = np.array([2, -3, -6, 14, -6, -3, 2]) / 21
    residuals = windows[finite] @ weights
    return float(1.4826 * np.median(np.abs(residuals)) / np.sqrt(1 - 7 / 21))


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


def _guided_start(hit, times, xyz, params):
    """Build a (10,) launch state in SI units from (N, 3) metres and (N,) seconds."""
    finite = np.isfinite(xyz).all(axis=1)
    if finite.sum() < 6:
        return None
    positions = xyz[finite]
    elapsed = times[finite] - hit
    prefix = np.argmin(positions[:, 2]) + 1
    if prefix >= 6:
        positions, elapsed = positions[:prefix], elapsed[:prefix]
    gravity = elapsed[:, None]**2 * np.array([0, 0, -G / 2])
    design = np.column_stack((np.ones(len(elapsed)), elapsed))
    pos, vel = np.linalg.lstsq(design, positions - gravity, rcond=None)[0]
    pos[2] = max(pos[2], params.radius)
    vel = np.clip(vel, -_VELOCITY_LIMIT, _VELOCITY_LIMIT)
    return np.r_[hit, pos, vel, np.zeros(3)]


def _initial_states(hit, times, pixels, cam, params, previous):
    times, pixels, candidates = _track_seeds(times, pixels)
    origin, rays = cam.ray(pixels)
    for i in candidates:
        heights = [1.0, 0.4]
        if previous is not None:
            heights.insert(0, max(previous[2], params.radius + 0.05))
        yield from _bounce_seeds(hit, times[0], times[i], origin, rays[0], rays[i], heights, params)
    prefix = candidates[0] + 1 if candidates and candidates[0] >= 5 else len(times)
    yield _ballistic_seed(hit, times[:prefix], pixels[:prefix], cam)


def _court_launch_seeds(hit, times, pixels, cam, side):
    # Estimate velocity from the opening track, with the first point on its
    # camera ray and the launch (back-extrapolated to hit) at a fixed court y.
    size = max(6, np.searchsorted(times, times[0] + 0.16, side="right"))
    elapsed = times[:size] - hit
    first = elapsed[0]
    origin, rays = cam.ray(pixels[:size])
    ray = rays[0]
    if abs(ray[1]) < 1e-8:
        return
    projections = np.eye(3) - rays[:, :, None] * rays[:, None, :]
    design = (elapsed - first)[:, None, None] * np.eye(3)
    design[:, :, 1] += first * ray / ray[1]
    design = (projections @ design).reshape(-1, 3)
    gravity = np.column_stack((np.zeros((size, 2)), -G / 2 * (elapsed**2 - first**2)))
    for y in side * np.array([8, 10, 12, 14]):
        base = (y - origin[1]) / ray[1]
        rhs = -(projections @ (base * ray + gravity)[:, :, None]).ravel()
        velocity = np.linalg.lstsq(design, rhs, rcond=None)[0]
        velocity = np.clip(velocity, -_VELOCITY_LIMIT, _VELOCITY_LIMIT)
        depth = base + first * velocity[1] / ray[1]
        if depth > 0:
            launch = origin + depth * ray - first * velocity
            launch[2] += G / 2 * first**2
            yield np.r_[hit, launch, velocity, np.zeros(3)]


def _bounce_seeds(hit, first, contact, origin, first_ray, contact_ray, heights, params, *,
                  topspin=0.0):
    """Shoot through the ground ray at contact (s) from launch heights (m)."""
    landing = _on_plane(origin, contact_ray, params.radius)
    if landing is None:
        return
    duration = contact - first
    for height in heights:
        launch = _on_plane(origin, first_ray, height)
        if launch is None:
            continue
        vel = (landing - launch) / duration
        vel[2] += G * duration / 2
        spin = np.zeros(3)
        if topspin:
            speed = np.linalg.norm(vel[:2])
            if speed:
                spin[:2] = topspin * np.array([-vel[1], vel[0]]) / speed
        # Correct the gravity-only seed for drag before shooting.
        for _ in range(4):
            if np.linalg.norm(vel) > 200:
                break
            _, xyz, _ = simulate_flight(
                launch, vel, spin, params, dt=0.008, t_max=duration, stop_at_ground=False,
            )
            vel += 1.2 * (landing - xyz[-1]) / duration
        if np.linalg.norm(vel) <= 200:
            yield np.r_[hit, launch - (first - hit) * vel, vel, spin]


def _contact_cue_seeds(hit, times, pixels, cam, params, onsets):
    # An image kink or an onset inside the window can seed a ground contact.
    # The optimized contact is free to move or disappear.
    times, pixels, kinks = _track_seeds(times, pixels)
    cues = np.union1d(onsets, times[kinks])
    cues = cues[(cues >= times[0] + 0.13) & (cues <= times[-1])]
    if not len(cues):
        return
    contact_pixels = np.column_stack([np.interp(cues, times, coord) for coord in pixels.T])
    origin, rays = cam.ray(np.vstack((pixels[0], contact_pixels)))
    for time, ray in zip(cues, rays[1:]):
        for topspin in (0.0, 250.0):
            yield from _bounce_seeds(
                hit, times[0], time, origin, rays[0], ray, (0.6, 0.9, 1.3), params,
                topspin=topspin,
            )


def _wide_bounce_seeds(hit, times, pixels, end, cam, params, previous, fitted_height):
    """Sample candidate contact times (s) spanning the observed flight and its tail."""
    times, pixels, _ = _track_seeds(times, pixels)
    # Use observed times for short tracks. A time grid also covers missed
    # frames and the interval from the last detection to the next hit.
    grid = np.linspace(times[0], end, 25, endpoint=False)[1:]
    candidates = np.union1d(grid, times[::max(1, len(times) // 24)])
    candidates = candidates[(candidates > times[0] + 0.04) & (candidates < end)]
    if not len(candidates):
        return
    # Extend the final image segment to seed contacts after the final detection.
    right = np.clip(np.searchsorted(times, candidates), 1, len(times) - 1)
    left = right - 1
    fraction = (candidates - times[left]) / (times[right] - times[left])
    contact_pixels = pixels[left] + fraction[:, None] * (pixels[right] - pixels[left])
    origin, rays = cam.ray(np.vstack((pixels[0], contact_pixels)))
    heights = [0.4, 1.0, 1.6]
    if previous is not None:
        heights.append(previous[2])
    elif params.radius < fitted_height <= 3:
        heights.append(fitted_height)
    for time, ray in zip(candidates, rays[1:]):
        yield time, _bounce_seeds(hit, times[0], time, origin, rays[0], ray, heights, params)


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


def _at_audio(state, hit, params, dt):
    """Sample the fitted flight in metres at the audio hit time in seconds."""
    xyz, _ = _trajectory(state, np.array([hit]), max(hit, state[0] + dt), params, dt)
    return xyz[0]


@dataclass
class _Solution:
    """Shooting state in SI units, inlier mask, RMS in pixels and robust data cost."""

    state: np.ndarray | None
    mask: np.ndarray
    rms: float = np.nan
    cost: float = np.inf


def _fit_shot(times, pixels, conf, hit, cam, params, previous, terminal, *,
              bounce_before=None, initial=None, link=None, single_shot=False, launch_side=0,
              contact_seeds=()):
    """Fit a shot from pixel observations at times in seconds."""
    end = times[-1]
    limits = np.repeat([_VELOCITY_LIMIT, 4000.0], 3)
    lower = np.r_[hit - 0.03, -np.inf, -np.inf, params.radius, -limits]
    upper = np.r_[hit + 0.03, np.full(3, np.inf), limits]
    if launch_side:
        if launch_side > 0:
            lower[2] = 6.0
        else:
            upper[2] = -6.0
        lower[3], upper[3] = max(params.radius, 0.3), 3.0
        if lower[3] >= upper[3]:
            return _Solution(None, np.zeros(len(times), dtype=bool))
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

    def errors(state, query, target, dt, at_end=False, airborne=False):
        if at_end:
            query = np.r_[query, bounce_before]
        horizon = bounce_before if at_end else end + terminal
        xyz, contacts = _trajectory(
            state, query, horizon, params, dt, stop_at_second_contact=single_shot,
            stop_at_ground=not airborne,
        )
        endpoint = xyz[-1] if at_end else None
        if at_end:
            xyz, query = xyz[:-1], query[:-1]
        if terminal and query[-1] == end:
            xyz[-1] = _terminal_sample(xyz[-1], contacts, end, terminal, cam, target[-1])
        camera_xyz = xyz @ cam.R.T + cam.t
        depth = camera_xyz[:, 2:]
        # A finite depth penalty keeps rejected trial states usable by SciPy.
        projected = (camera_xyz[:, :2] @ cam.K[:2, :2].T
                     / np.maximum(depth, 0.001) + cam.K[:2, 2])
        residual = projected - target + np.minimum(depth - 0.001, 0) * 1000
        return residual, endpoint

    def solve(start, mask, dt, budget, tolerance, coarse=False, height=None, airborne=False):
        query, target = times[mask], pixels[mask]
        weights = np.sqrt((conf * preweight**2 if coarse else conf)[mask, None])
        end_link = link is not None and link[0] == "end"

        def residual(state):
            # Choosing a launch time along the same flight is a gauge freedom.
            # The audio prior selects a point on that flight.
            residual, endpoint = errors(state, query, target, dt, at_end=end_link,
                                        airborne=airborne)
            track = (residual * weights).ravel()
            audio = (state[0] - hit) / 0.015
            if link is not None:
                point = endpoint if end_link else _at_audio(state, hit, params, dt)
                return np.r_[track, audio, 6 * (point - link[1])]
            if previous is not None and (noise > 0.65 or (coarse and initial is None)):
                at_audio = state[1:4] + (hit - state[0]) * state[4:7]
                return np.r_[track, audio, 1.5 * (at_audio - previous)]
            return np.r_[track, audio]

        lo, hi = lower.copy(), upper.copy()
        if height is not None:
            lo[3], hi[3] = height - 1e-5, height + 1e-5
        # On noisier candidate tracks, keep distant residuals influential
        # during seed search. The inlier fit and final score use the usual loss.
        loss_scale = 12 if launch_side and coarse and noise >= 0.35 else 2
        return least_squares(
            residual, start, bounds=(lo, hi), x_scale=scale,
            loss=_soft_l1, f_scale=loss_scale, max_nfev=budget,
            ftol=tolerance, xtol=tolerance, gtol=tolerance, diff_step=1e-5,
        )

    coarse_mask = np.ones(len(times), dtype=bool)
    if terminal and len(times) > 6 and end - hit > 1:
        coarse_mask[-1] = False
    # Candidate windows have many more fits than a rally with known hits.
    # Use coarser RK4 steps for their search and score on the 2 ms trajectory.
    coarse_dt = 0.024 if launch_side else (0.008 if single_shot else 0.004)
    dt = 0.002
    refine_dt = dt
    if launch_side:
        refine_dt = 0.012
    elif noise > 0.65 and (bounce_before is not None or link is not None or single_shot):
        refine_dt = 0.004

    def has_contact(state, step=dt):
        duration = bounce_before - state[0]
        local, positions, velocities = simulate_flight(
            state[1:4], state[4:7], state[7:], params, dt=step, t_max=max(duration, 0.0),
        )
        return local[-1] < duration and positions[-1, 2] == params.radius and velocities[-1, 2] <= 0

    def scored_start(state, step):
        state = np.clip(state, lower, upper)
        residual, _ = errors(state, times[coarse_mask], pixels[coarse_mask], step)
        squared = (conf * preweight**2)[coarse_mask, None] * (residual / 2)**2
        return np.sum(np.sqrt(1 + squared) - 1), state

    def measured(state, mask, residual):
        # Compare every candidate on the same observations, including rejected
        # points with bounded influence, without charging for either link.
        squared = conf[:, None] * preweight[:, None]**2 * np.clip(residual / 2, -4, 4)**2
        rms = np.sqrt(np.mean(np.sum(residual[mask]**2, axis=1)))
        return _Solution(state, mask, float(rms), float(np.sum(_soft_l1(squared)[0])))

    def refine(state):
        residual, _ = errors(state, times, pixels, dt)
        mask = np.linalg.norm(residual, axis=1) <= 8
        while mask.sum() >= 6:
            budget = 24 if launch_side else (65 if link is None else 35)
            tolerance = 1e-7 if launch_side else 1e-10
            state = solve(state, mask, refine_dt, budget, tolerance).x
            residual, _ = errors(state, times, pixels, dt)
            keep = mask & (np.linalg.norm(residual, axis=1) <= 8)
            if np.array_equal(mask, keep):
                return measured(state, mask, residual)
            mask = keep
        return _Solution(None, mask)

    if initial is not None:
        if link is not None:
            return refine(initial)
        # Check the launch before a bounce or drag errors can accumulate.
        # A seed far from the early track can converge to a spurious flight.
        early = times <= hit + 0.2
        if early.sum() >= 6:
            residual, _ = errors(initial, times[early], pixels[early], coarse_dt)
            if np.median(np.linalg.norm(residual, axis=1)) > 0.08 * cam.width:
                return _Solution(None, np.zeros(len(times), dtype=bool))
        # Fit the whole track before rejecting outliers: a ballistic start
        # can be many pixels off before accounting for drag and spin.
        state = solve(initial, coarse_mask, refine_dt, 65, 1e-9, coarse=True).x
        residual, _ = errors(state, times, pixels, dt)
        mask = np.linalg.norm(residual, axis=1) <= 8
        # A low RMS on a short stretch can hide a fit to the wrong flight.
        if mask.sum() < 6 or preweight[mask].sum() < 0.9 * preweight.sum():
            return _Solution(None, mask)
        return measured(state, mask, residual)

    seeds = list(_initial_states(hit, times, pixels, cam, params, previous))
    if launch_side:
        seeds.extend(_court_launch_seeds(hit, times, pixels, cam, launch_side))
        seeds.extend(_contact_cue_seeds(hit, times, pixels, cam, params, contact_seeds))
    starts = [scored_start(state, coarse_dt) for state in seeds]
    starts.sort(key=lambda item: item[0])
    best = None
    tried = []
    start_count = 2 if launch_side else 4
    for _, state in starts[:start_count]:
        fitted = solve(state, coarse_mask, coarse_dt, 20 if launch_side else 30,
                       1e-6 if launch_side else 1e-7, coarse=True)
        tried.append(fitted.x)
        if best is None or fitted.cost < best.cost:
            best = fitted
        residual, _ = errors(best.x, times[coarse_mask], pixels[coarse_mask], coarse_dt)
        residual = np.linalg.norm(residual, axis=1)
        if (np.median(residual) < max(0.09, 0.9 * noise)
                and np.quantile(residual, 0.75) < max(0.25, 2.5 * noise)):
            break

    state = best.x
    residual, _ = errors(state, times, pixels, dt)
    residual = np.linalg.norm(residual, axis=1)
    if not launch_side and noise < 0.35 and 1e-5 < np.median(residual) < 0.18 and not (
        _trajectory(state, times[:0], end, params, dt, stop_at_second_contact=single_shot)[1]
    ):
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
    best = refine(state)
    weak_fit = (best.state is None or best.rms > max(2.5, 1.5 * noise)
                or best.mask.sum() < 0.9 * len(times))
    if launch_side and not weak_fit:
        _, contacts = _trajectory(best.state, times[:0], end, params, coarse_dt,
                                  stop_at_second_contact=True)
        weak_fit = (len(contacts) == 2 and contacts[-1][0] < end - terminal
                    or bool(contacts) and (contacts[0][0] - best.state[0] < 0.12
                                           or contacts[0][1][1] * launch_side >= 0))
    if launch_side and weak_fit:
        # When observations end before a bounce, trial states that hit the
        # ground too early can hide the free-flight solution from the solver.
        # Fit through that discontinuity to get a seed, then score normally.
        ballistic = np.clip(_ballistic_seed(hit, times, pixels, cam), lower, upper)
        fitted = solve(ballistic, coarse_mask, coarse_dt, 20, 1e-6,
                       coarse=True, airborne=True)
        candidate = refine(fitted.x)
        if candidate.cost < best.cost:
            best = candidate
    if bounce_before is None and (best.state is None or best.rms > max(2.5, 1.5 * noise)
                                  or best.mask.sum() < 0.85 * len(times)):
        # A kink seed can be misleading when the bounce falls just outside
        # the window or the first detections include clutter. Consider fits
        # seeded by longer stretches of free flight as well.
        seed_times, seed_pixels, kinks = _track_seeds(times, pixels)
        size = len(seed_times)
        windows = (slice(None), slice(None, max(6, 2 * size // 3)),
                   slice(min(size // 3, size - 5), None))
        alternatives = [scored_start(_ballistic_seed(
            hit, seed_times[window], seed_pixels[window], cam,
        ), coarse_dt) for window in windows]
        if kinks and seed_times[0] - hit > 0.06:
            # The first detected ball may already be above racket height.
            origin, rays = cam.ray(seed_pixels)
            for i in kinks:
                alternatives.extend(scored_start(start, coarse_dt) for start in _bounce_seeds(
                    hit, seed_times[0], seed_times[i], origin, rays[0], rays[i], (1.6, 2.2), params,
                ))
        alternative_count = 1 if launch_side else 3
        for _, start in sorted(alternatives, key=lambda item: item[0])[:alternative_count]:
            fitted = solve(start, coarse_mask, coarse_dt, 24 if launch_side else 45,
                           1e-6 if launch_side else 1e-7, coarse=True)
            candidate = refine(fitted.x)
            if candidate.cost < best.cost:
                best = candidate
    if bounce_before is None or (best.state is not None and has_contact(best.state)):
        return best

    # Also seed a contact just before the next hit from the fitted free
    # flight. Translating launch height leaves the pre-contact velocity
    # unchanged, so this covers a late contact outside the observed frames.
    free = best.state if best.state is not None else state
    duration = bounce_before - free[0] - dt
    if duration > 0:
        _, positions, velocities = simulate_flight(
            free[1:4], free[4:7], free[7:], params, dt=dt, t_max=duration, stop_at_ground=False,
        )
        height = positions[-1, 2]
        if velocities[-1, 2] < 0 and params.radius < height <= free[3]:
            seed = free.copy()
            seed[3] -= height - params.radius
            tried.append(seed)

    # Rank many inexpensive starts, then optimise the strongest starts from
    # distinct contact times so a single apparent kink cannot fill the budget.
    search_dt = 0.008
    ranked = []
    for time, seeds in _wide_bounce_seeds(
        hit, times, pixels, bounce_before, cam, params, previous, state[3],
    ):
        scores = [scored_start(seed, search_dt) for seed in seeds]
        if scores:
            cost, seed = min(scores, key=lambda item: item[0])
            ranked.append((cost, time, seed))
    ranked.sort(key=lambda item: item[0])
    selected = []
    spacing = (bounce_before - times[0]) / 24
    for _, time, seed in ranked:
        if all(abs(time - other) >= spacing for other in selected):
            selected.append(time)
            tried.append(seed)
            tried.append(solve(seed, coarse_mask, search_dt, 32, 1e-6, coarse=True).x)
            if len(selected) == 6:
                break
    bounced = []
    for candidate in tried:
        if has_contact(candidate, search_dt):
            residual, _ = errors(candidate, times, pixels, dt)
            mask = np.linalg.norm(residual, axis=1) <= 8
            if mask.sum() >= 6 and has_contact(candidate):
                bounced.append(measured(candidate, mask, residual))
    bounced.sort(key=lambda fit: fit.cost)
    for fit in bounced[:2]:
        refined = refine(fit.state)
        if refined.state is not None and has_contact(refined.state):
            bounced.append(refined)
    if bounced:
        candidate = min(bounced, key=lambda fit: fit.cost)
        if candidate.cost <= 2 * best.cost:
            return candidate
    return best


def _fit_window(times, uv, conf, indices, hit, cam, params, previous, terminal, *,
                bounce_before=None, initial=None, link=None, single_shot=True, launch_prior=False,
                contact_seeds=()):
    """Fit the observed frames in a window using the rally's shot solver."""
    if len(indices) < 6:
        return _Solution(None, np.ones(len(indices), dtype=bool))

    def fit(side=0):
        return _fit_shot(
            times[indices], uv[indices], conf[indices], hit, cam, params, previous, terminal,
            bounce_before=bounce_before, initial=initial, link=link,
            single_shot=single_shot, launch_side=side, contact_seeds=contact_seeds,
        )

    return min((fit(-1), fit(1)), key=lambda solution: solution.cost) if launch_prior else fit()


def fit_rally(uv, conf, cam: Camera, fps: float, hit_times, params: BallParams | None = None,
              *, assume_bounce=True, init_xyz=None) -> FitResult:
    """Fit ball positions in metres from detections in pixels and hit times in seconds.

    Detections have shape (N, 2) and confidences (N,). Frame i is sampled at
    i / fps seconds. Audio hit times (H,) partition the frames and constrain
    each fitted launch time to within 30 milliseconds. Optional init_xyz gives
    (N, 3) starting positions in metres and may include NaN rows. Each shot
    with guidance enabled records one guided fit or fallback in FIT_STATS.
    Guided fits must have a reprojection RMS within the larger of 3 pixels and
    1.5 times the shot's estimated per-axis pixel noise. If the estimate is
    unavailable, the limit is 3 pixels.
    By default, prefer a ground contact before the next hit and use consistent
    neighbouring positions to refine the fits. Set assume_bounce=False for volleys.
    A single hit uses one rebound and holds the ball at the end of that rebound.
    """
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be positive and finite")
    params = BallParams() if params is None else params
    uv, conf = np.asarray(uv, dtype=float), np.asarray(conf, dtype=float)
    if init_xyz is not None:
        init_xyz = np.asarray(init_xyz, dtype=float)
        if init_xyz.shape != (len(uv), 3):
            raise ValueError("init_xyz must have shape (N, 3) for N detection frames")
    hits = np.sort(np.asarray(hit_times, dtype=float))
    if not np.isfinite(hits).all():
        raise ValueError("hit times must be finite")
    times = np.arange(len(uv)) / fps
    result = FitResult(np.full((len(times), 3), np.nan), [], np.zeros(len(times), dtype=bool))
    observed = np.isfinite(uv).all(axis=1) & np.isfinite(conf) & (conf > 0)
    edges = np.searchsorted(times, hits)
    ends = np.r_[hits[1:], max(len(times) - 0.5, 0) / fps]
    stops = np.r_[edges[1:], len(times)]
    detections = [np.flatnonzero(observed[first:last]) + first for first, last in zip(edges, stops)]
    single_shot = len(hits) == 1

    def fit(index, previous=None, initial=None, link=None):
        indices = detections[index]
        final = index == len(hits) - 1
        terminal = 0.5 / fps if final and len(indices) and indices[-1] == len(times) - 1 else 0.0
        return _fit_window(
            times, uv, conf, indices, hits[index], cam, params, previous, terminal,
            bounce_before=ends[index] if assume_bounce and not final else None,
            initial=initial, link=link, single_shot=single_shot,
        )

    def boundary(index, solution):
        """Return the endpoint in metres and whether contact precedes it."""
        if solution.state is None:
            return None, False
        final = index == len(hits) - 1
        if final and not assume_bounce:
            return None, False
        end = ends[index]
        query = ends[:0] if final else ends[index:index + 1]
        xyz, contacts = _trajectory(solution.state, query, end, params, 0.002)
        return (None if final else xyz[0]), bool(contacts and contacts[0][0] < end)

    def launch_at_audio(index, solution):
        return _at_audio(solution.state, hits[index], params, 0.002)

    solutions, endpoints, bounced = [], [], []
    previous = None
    for index in range(len(hits)):
        if init_xyz is None:
            solution = fit(index, previous)
            endpoint, contact = boundary(index, solution)
        else:
            frames = slice(edges[index], stops[index])
            start = _guided_start(hits[index], times[frames], init_xyz[frames], params)
            solution = fit(index, previous, initial=start) if start is not None else None
            noise = pixel_noise(uv[frames], fps)
            limit = 3.0 if np.isnan(noise) else max(3.0, 1.5 * noise)
            if solution is not None and solution.state is not None and solution.rms <= limit:
                endpoint, contact = boundary(index, solution)
                guided = contact or not assume_bounce or index == len(hits) - 1
            else:
                guided = False
            if guided:
                FIT_STATS["guided"] += 1
            else:
                solution = fit(index, previous)
                endpoint, contact = boundary(index, solution)
                FIT_STATS["fallback"] += 1
        solutions.append(solution)
        endpoints.append(endpoint)
        bounced.append(contact)
        previous = endpoint if not assume_bounce or (contact and solution.rms <= 3) else None

    if assume_bounce:
        for left in range(len(hits) - 1):
            right = left + 1
            endpoint = endpoints[left]
            if endpoint is None or solutions[right].state is None:
                continue
            launch = launch_at_audio(right, solutions[right])
            gap = np.linalg.norm(endpoint - launch)
            if gap <= 0.5:
                continue
            if solutions[left].rms > solutions[right].rms:
                index, side, target = left, "end", launch
            else:
                index, side, target = right, "start", endpoint
            original = solutions[index]
            candidate = fit(index, initial=original.state, link=(side, target))
            if candidate.state is None or candidate.cost > 1.1 * original.cost:
                continue
            new_end, contact = boundary(index, candidate)
            point = new_end if side == "end" else launch_at_audio(index, candidate)
            if (bounced[index] and not contact) or np.linalg.norm(point - target) >= gap:
                continue
            solutions[index], endpoints[index], bounced[index] = candidate, new_end, contact

    for index, (solution, end, first, last) in enumerate(zip(solutions, ends, edges, stops)):
        state, mask = solution.state, solution.mask
        n_obs = int(mask.sum())
        if state is None:
            result.shots.append(_empty_shot(n_obs))
            continue
        queries = times[first:last]
        xyz, contacts = _trajectory(
            state, queries, end, params, 0.002, stop_at_second_contact=single_shot,
        )
        if index == len(hits) - 1:
            xyz[-1] = _terminal_sample(
                xyz[-1], contacts, queries[-1], 0.5 / fps, cam,
                uv[-1] if observed[-1] else None,
            )
        if not result.shots:
            xyz[times[first:last] < state[0] - 1e-7] = np.nan
        result.xyz[first:last] = xyz
        result.inlier[detections[index][mask]] = True
        contacts = [(time, pos) for time, pos in contacts if time < end]
        result._contacts.extend(contacts)
        bounce_time, bounce_xyz = contacts[0] if contacts else (np.nan, np.full(3, np.nan))
        result.shots.append(ShotFit(
            float(state[0]), state[1:4], state[4:7], state[7:], float(bounce_time),
            bounce_xyz, solution.rms, n_obs,
        ))
    return result


@dataclass
class _SegmentFit:
    launch: np.ndarray
    cost: float
    xyz: np.ndarray
    contacts: list[np.ndarray]


def fit_segment(uv, conf, cam, fps, t_start, t_end, params=None):
    """Fit one shot to detections in [t_start, t_end), with times in seconds.

    The launch time can move by 30 ms. Launch position has |y| >= 6 m
    and 0.3 <= z <= 3 m. Return the launch position, reprojection cost, path
    at detection times, and contacts before t_end, or None if the fit fails.
    """
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be positive and finite")
    params = BallParams() if params is None else params
    uv, conf = np.asarray(uv, dtype=float), np.asarray(conf, dtype=float)
    if not uv.size:
        return None
    times = np.arange(len(uv)) / fps
    observed = np.isfinite(uv).all(axis=1) & np.isfinite(conf) & (conf > 0)
    indices = np.flatnonzero(observed & (times >= t_start) & (times < t_end))
    fit = _fit_window(times, uv, conf, indices, t_start, cam, params, None, 0.0,
                      launch_prior=True)
    if fit.state is None:
        return None
    xyz, contacts = _trajectory(fit.state, times[indices], t_end, params, 0.002,
                                stop_at_second_contact=True)
    return _SegmentFit(fit.state[1:4], fit.cost, xyz,
                       [pos for time, pos in contacts if time < t_end])


def segment_ok(xyz, contacts, *, final=False) -> bool:
    """Check net crossings and ground contacts that precede the shot's end."""
    xyz = np.asarray(xyz)
    if len(xyz) < 2:
        return False
    y = xyz[:, 1]
    if not np.isfinite(y).all() or y[0] == 0:
        return False
    hitter_side = np.sign(y[0])
    if len(contacts) > 1 or (len(contacts) and np.sign(contacts[0][1]) != -hitter_side):
        return False
    sides = np.sign(y[y != 0])
    crossings = np.count_nonzero(sides[1:] != sides[:-1])
    toward_net = hitter_side * y[-1] > 0 and hitter_side * (y[-1] - y[-2]) < 0
    return bool(crossings == 1 or (final and crossings == 0 and toward_net))


def track_turns(uv, fps, onsets, *, conf=None):
    """Return frame times of sustained image-row reversals away from onsets."""
    if len(uv) < 7:
        return np.empty(0)
    pixels = np.asarray(uv, dtype=float)
    observed = np.isfinite(pixels).all(axis=1)
    if conf is not None:
        conf = np.asarray(conf, dtype=float)
        observed &= np.isfinite(conf) & (conf > 0)
    rows = np.where(observed, pixels[:, 1], np.nan)
    # Interpolate an isolated dropped frame before smoothing so it does
    # not break a sustained run. Longer gaps still break the run.
    gaps = np.flatnonzero(observed[:-2] & ~observed[1:-1] & observed[2:]) + 1
    rows[gaps] = (rows[gaps - 1] + rows[gaps + 1]) / 2
    padded = np.pad(rows, 1, mode="edge")
    left = np.where(np.isfinite(padded[:-2]), padded[:-2], rows)
    right = np.where(np.isfinite(padded[2:]), padded[2:], rows)
    direction = np.sign(np.diff((left + rows + right) / 3))
    edges = np.r_[0, np.flatnonzero(direction[1:] != direction[:-1]) + 1, len(direction)]
    turns = []
    for start, stop in zip(edges[:-1], edges[1:]):
        if stop - start < 3 or stop == len(direction) or abs(direction[start]) != 1:
            continue
        # A flat extremum can fall between frames after averaging.
        resume = stop
        if direction[stop] == 0:
            resume = edges[np.searchsorted(edges, stop) + 1]
        if resume + 3 > len(direction):
            continue
        if np.all(direction[resume:resume + 3] == -direction[start]):
            turns.append(((stop + resume) // 2) / fps)
    onsets = np.asarray(onsets)
    return np.array([t for t in turns if np.all(np.abs(t - onsets) > 0.15 + 1e-12)], dtype=float)


def label_onsets(uv, conf, cam: Camera, fps, onsets, params=None, *,
                 hit_penalty=None, max_shot_s=3.0, silent_penalty=None,
                 extra_candidates=True) -> np.ndarray:
    """Return racket hits among audio onsets and optional image-row turns.

    Detections are (N, 2) pixels with (N,) confidence, sampled at i / fps.
    Each shot uses a court-constrained single-shot fit, with one rebound
    allowed. A turn costs silent_penalty, which defaults to three hit penalties.
    An empty onset list returns no hits.
    Cover the earliest detection that can start a complete sequence of
    shots. From there, minimise robust reprojection cost plus a penalty per
    hit, including when several onsets precede the same first detection.
    This allows a toss before the sequence while preventing a cheaper suffix
    from winning simply because it explains fewer detections.

    At the estimated per-axis pixel_noise, the default penalty charges one
    soft-L1 term per coordinate for a maximum-length shot, weighted by the
    maximum detection confidence, plus one extra frame. Concavity in the
    squared residual bounds the full cost of a shot with that RMS noise.
    The saving from even a perfect split therefore falls below the penalty.
    The noise estimate has a 0.5 px floor and defaults to 1 px if unavailable.
    """
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be positive and finite")
    params = BallParams() if params is None else params
    uv, conf = np.asarray(uv, dtype=float), np.asarray(conf, dtype=float)
    onsets = np.asarray(onsets)
    onsets = np.unique(onsets[np.isfinite(onsets)])
    if not uv.size or not len(onsets):
        return onsets[:0]
    observed = np.isfinite(uv).all(axis=1) & np.isfinite(conf) & (conf > 0)
    detections = np.flatnonzero(observed)
    if len(detections) < 6:
        return onsets[:0]

    times = np.arange(len(uv)) / fps
    turns = track_turns(uv, fps, onsets, conf=conf) if extra_candidates else np.empty(0)
    candidates = np.sort(np.concatenate((onsets, turns))) if len(turns) else onsets
    last_time = times[detections[-1]]
    offsets = np.searchsorted(times[detections], candidates)
    frame_edges = np.searchsorted(times, candidates)
    count = len(candidates)
    half_frame = 0.5 / fps
    if hit_penalty is None:
        noise = pixel_noise(np.where(observed[:, None], uv, np.nan), fps)
        noise = max(noise, 0.5) if np.isfinite(noise) else 1.0
        max_obs = min(len(detections), np.floor(max_shot_s * fps) + 1)
        variance = np.max(conf[detections]) * (noise / 2)**2
        hit_penalty = 2 * (max_obs + 1) * _soft_l1(variance)[0]
    if silent_penalty is None:
        silent_penalty = 3 * hit_penalty
    penalties = np.where(np.isin(candidates, turns), silent_penalty, hit_penalty)

    @cache
    def fit_candidate(i, stop, terminal):
        # Several boundaries in a detection gap can share this exact fit.
        indices = detections[offsets[i]:stop]
        return _fit_window(times, uv, conf, indices, float(candidates[i]), cam, params, None,
                           terminal, launch_prior=True, contact_seeds=onsets)

    def segment(i, j):
        final = j == count
        stop = len(detections) if final else offsets[j]
        indices = detections[offsets[i]:stop]
        last_frame = detections[-1] if final else frame_edges[j] - 1
        terminal = half_frame if len(indices) and indices[-1] == last_frame else 0.0
        fit = fit_candidate(i, stop, terminal)
        if fit.state is None or not np.isfinite(fit.cost):
            return np.inf

        # Check the simulated flight between the detections, including gaps.
        start = fit.state[0]
        end = times[indices[-1]]
        if start >= end:
            return np.inf
        dt = 0.002
        query = np.linspace(start, end, 1 + int(np.ceil((end - start) / dt)))
        boundary = end + terminal if final else candidates[j]
        xyz, contacts = _trajectory(
            fit.state, query, boundary, params, dt, stop_at_second_contact=True,
        )
        # A second bounce that occurs in the last sampling interval is the
        # terminal point. Any earlier contact would leave multiple frames
        # after the second bounce.
        if final and len(contacts) == 2 and contacts[-1][0] > end - 1 / fps:
            contacts = contacts[:1]
        contacts = [pos for time, pos in contacts if time < boundary]
        return fit.cost if segment_ok(xyz, contacts, final=final) else np.inf

    costs = np.full(count, np.inf)
    following = np.full(count, count, dtype=int)
    for i in range(count - 1, -1, -1):
        penalty = penalties[i]
        if len(detections) - offsets[i] >= 6 and last_time - candidates[i] <= max_shot_s:
            costs[i] = segment(i, count) + penalty
        for j in range(i + 1, count):
            if candidates[j] - candidates[i] > max_shot_s:
                break
            # The segment loss is nonnegative. A suffix that is already more
            # expensive than the incumbent cannot improve it.
            if penalty + costs[j] < costs[i] and offsets[j] - offsets[i] >= 6:
                cost = segment(i, j) + penalty + costs[j]
                if cost < costs[i]:
                    costs[i], following[i] = cost, j

    starts = np.flatnonzero(np.isfinite(costs))
    if not len(starts):
        return onsets[:0]
    starts = starts[offsets[starts] == offsets[starts[0]]]
    selected = []
    i = starts[np.argmin(costs[starts])]
    while i < count:
        selected.append(i)
        i = following[i]
    return candidates[selected]


def reconstruct(uv, conf, cam_or_kp, fps, events=None, *, img_size=None,
                net_kp_uv=None, hit_times=None, init_xyz=None) -> np.ndarray:
    """Return (N, 3) positions in metres from (N, 2) detections in pixels.

    Use (N,) confidences, fps in Hz, and hit times (H,) in seconds. Supply a
    Camera or court (14, 2) and optional net (3, 2) keypoints in pixels.
    Optional init_xyz supplies (N, 3) starting positions in metres.
    """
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
    return fit_rally(uv, conf, cam, fps, hit_times, init_xyz=init_xyz).xyz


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
