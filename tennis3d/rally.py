"""Generate continuous tennis rallies and sample them at a fixed frame rate."""

from dataclasses import dataclass
from math import hypot, sqrt

import numpy as np
from scipy.optimize import brentq, root

from .court import HALF_LENGTH, SINGLES_HALF_WIDTH, is_in, net_height
from .physics import (
    BALL_RADIUS, G, BallParams, _crossing_fraction, _interpolate, bounce, simulate_flight,
)


@dataclass
class Event:
    """A hit or bounce in seconds and metres, with its nearest sample index."""

    kind: str
    time: float
    frame: int
    xyz: np.ndarray
    is_in: bool | None


@dataclass
class Rally:
    """Frame rate in Hz, times in seconds, positions in metres, velocities in m/s and spin in rad/s."""

    fps: float
    t: np.ndarray
    xyz: np.ndarray
    vel: np.ndarray
    spin: np.ndarray
    events: list[Event]
    shot_is_in: list[bool]


def _target(rng, receiving_side, out):
    # Leave room for the launch solver's 5 cm landing tolerance.
    x_limit = SINGLES_HALF_WIDTH - 0.35
    if out and rng.random() < 0.5:
        x = rng.uniform(-x_limit, x_limit)
        y = HALF_LENGTH + rng.uniform(0.15, 1.45)
    else:
        y = rng.uniform(7.3, 10.8)
        if out:
            x = rng.choice((-1, 1)) * (SINGLES_HALF_WIDTH + rng.uniform(0.15, 1.45))
        else:
            x = rng.uniform(-x_limit, x_limit)
    return np.array([x, receiving_side * y])


def _at_y(flight, level, direction):
    times, positions, velocities = flight
    indices = np.flatnonzero(direction * (positions[:, 1] - level) >= 0)
    if not len(indices):
        return None
    i = int(indices[0])
    if i == 0:
        return 0.0, positions[0], velocities[0]
    h = times[i] - times[i - 1]
    s = _crossing_fraction(
        positions[i - 1, 1], velocities[i - 1, 1], positions[i, 1], velocities[i, 1], h, level,
    )
    position, velocity = _interpolate(
        positions[i - 1], velocities[i - 1], positions[i], velocities[i], h, s,
    )
    position[1] = level
    return times[i - 1] + s * h, position, velocity


def _launch(rng, start, target, direction, params, dt):
    """Solve for a landing and net crossing in metres with integration steps in seconds."""
    delta = target - start[:2]
    net_fraction = -start[1] / delta[1]
    net_x = start[0] + net_fraction * delta[0]
    clearance = rng.uniform(0.5, 1.8)
    # A drag-free trajectory provides an initial guess for all three velocities.
    net_z = net_height(net_x) + BALL_RADIUS + clearance
    straight_z = start[2] * (1 - net_fraction) + params.radius * net_fraction
    duration = sqrt(2 * max(net_z - straight_z, 0.55) / (G * net_fraction * (1 - net_fraction)))
    vz = (params.radius - start[2]) / duration + G * duration / 2
    angular_speed = rng.uniform(-200, 0) if rng.random() < 0.2 else rng.uniform(0, 400)
    latest = None

    def residual(velocity):
        nonlocal latest
        vx, vy, _ = velocity
        speed = hypot(vx, vy)
        spin = angular_speed * np.array([-vy, vx, 0.0]) / speed if speed else np.zeros(3)
        flight = simulate_flight(start, velocity, spin, params, dt=dt)
        landing = flight[1][-1]
        crossing = _at_y(flight, 0.0, direction)
        point = landing if crossing is None else crossing[1]
        latest = velocity.copy(), flight, spin, crossing
        height_error = point[2] - net_height(point[0]) - BALL_RADIUS - clearance
        return (*(landing[:2] - target), height_error)

    guess = (*(1.2 * delta / duration), vz)
    solution = root(residual, guess, options={"xtol": 1e-5, "maxfev": 24})
    if not np.array_equal(solution.x, latest[0]):
        residual(solution.x)
    _, flight, spin, crossing = latest
    _, xyz, vel = flight
    if xyz[-1, 2] != params.radius or vel[-1, 2] >= 0:
        return None
    if np.linalg.norm(xyz[-1, :2] - target) > 0.05:
        return None
    # A short flight to a distant target can require more than the 75 m/s speed limit.
    if np.any(np.linalg.norm(vel, axis=1) >= 75.0):
        return None

    if crossing is None:
        return None
    _, point, _ = crossing
    if point[2] < net_height(point[0]) + BALL_RADIUS + 0.05:
        return None
    return flight, spin


def _return_contact(flight, height):
    """Find the rebound apex or descending contact at height in metres."""
    times, positions, velocities = flight
    descending = np.flatnonzero(velocities[:, 2] <= 0)
    if not len(descending) or descending[0] == 0:
        return None

    right = descending[0]
    left = right - 1
    step = times[right] - times[left]
    states = positions[left], velocities[left], positions[right], velocities[right]
    apex_fraction = brentq(lambda s: _interpolate(*states, step, s)[1][2], 0.0, 1.0)
    apex, apex_velocity = _interpolate(*states, step, apex_fraction)
    apex_time = times[left] + apex_fraction * step
    if apex[2] <= height:
        return apex_time, apex

    below = np.flatnonzero(positions[right:, 2] <= height)
    if not len(below):
        return None
    if below[0] == 0:
        time, point, velocity = apex_time, apex, apex_velocity
    else:
        right += below[0]
        time, point, velocity = times[right - 1], positions[right - 1], velocities[right - 1]
    step = times[right] - time
    fraction = _crossing_fraction(
        point[2], velocity[2], positions[right, 2], velocities[right, 2], step, height,
    )
    contact, _ = _interpolate(point, velocity, positions[right], velocities[right], step, fraction)
    contact[2] = height
    return time + fraction * step, contact


def _sample(segments, events, shot_is_in, fps, end):
    for event in events:
        event.frame = round(event.time * fps)
    # A terminal bounce can be closer to the frame just after contact.
    last_frame = max(int(np.floor(end * fps)), events[-1].frame)
    times = np.arange(last_frame + 1, dtype=np.float64) / fps
    xyz = np.empty((len(times), 3))
    vel = np.empty_like(xyz)
    spin = np.empty_like(xyz)
    for start, duration, flight, angular in segments:
        local_t, positions, velocities = flight
        first = np.searchsorted(times, start)
        last = np.searchsorted(times, start + duration)
        if start + duration == end:
            last = len(times)
        # Use the terminal state if the nearest frame falls after contact.
        queries = np.minimum(times[first:last] - start, duration)
        if len(local_t) == 1:
            xyz[first:last], vel[first:last] = positions[0], velocities[0]
        else:
            right = np.clip(np.searchsorted(local_t, queries, side="right"), 1, len(local_t) - 1)
            left = right - 1
            h = local_t[right] - local_t[left]
            fraction = (queries - local_t[left]) / h
            xyz[first:last], vel[first:last] = _interpolate(
                positions[left], velocities[left], positions[right], velocities[right],
                h[:, None], fraction[:, None],
            )
        spin[first:last] = angular

    return Rally(fps, times, xyz, vel, spin, events, shot_is_in)


def generate_rally(rng, fps=50.0, n_shots=(2, 6), p_out=0.1, params=None) -> Rally:
    """Generate a rally at fps samples/s using only the supplied random generator."""
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be positive and finite")
    minimum, maximum = n_shots
    if minimum < 1 or maximum < minimum:
        raise ValueError("n_shots must give a positive minimum and a maximum at least as large")
    if params is None:
        params = BallParams()

    count = rng.integers(minimum, maximum + 1)
    final_out = rng.random() < p_out
    dt = min(0.004, 1 / (10 * fps))
    for _ in range(24):
        start = np.array([rng.uniform(-3, 3), rng.uniform(-13, -11), rng.uniform(0.4, 1.6)])
        events = []
        segments = []
        shot_is_in = []
        time = 0.0
        for shot in range(count):
            direction = 1 if shot % 2 == 0 else -1
            final = shot == count - 1
            out = final and final_out
            for _ in range(12):
                target = _target(rng, direction, out)
                solved = _launch(rng, start, target, direction, params, dt)
                if solved is None:
                    continue
                flight, angular = solved
                flight_t, positions, velocities = flight
                landing = positions[-1]
                call = is_in(landing[:2], direction)
                if call == out:
                    continue
                outgoing, rebound_spin = bounce(velocities[-1], angular, params)
                rebound = simulate_flight(
                    landing, outgoing, rebound_spin, params, dt=dt, t_max=1.5 if final else 10.0,
                )
                if final:
                    duration = rebound[0][-1]
                    break

                hit = _return_contact(rebound, rng.uniform(0.6, 1.3))
                if hit is not None and abs(hit[1][1]) <= HALF_LENGTH + 6:
                    duration, next_start = hit
                    break
            else:
                break

            events.append(Event("hit", time, 0, start, None))
            first_duration = flight_t[-1]
            segments.append((time, first_duration, flight, angular))
            time += first_duration
            events.append(Event("bounce", time, 0, landing, call))
            shot_is_in.append(call)
            segments.append((time, duration, rebound, rebound_spin))
            time += duration
            if final:
                last = rebound[1][-1]
                if len(rebound[0]) > 1 and last[2] == params.radius:
                    events.append(Event("bounce", time, 0, last, is_in(last[:2], direction)))
                return _sample(segments, events, shot_is_in, fps, time)
            start = next_start

    raise RuntimeError("Could not generate a rally within the retry limit")
