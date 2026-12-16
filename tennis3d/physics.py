"""Flight and bounce dynamics in SI units."""

from dataclasses import dataclass
from math import pi, sqrt

import numpy as np
from scipy.optimize import brentq

G = 9.81
BALL_MASS = 0.057
BALL_RADIUS = 0.0335
AIR_DENSITY = 1.21
DRAG_COEFF = 0.55


@dataclass
class BallParams:
    """Mass in kg, radius in metres, air density in kg/m³, and dimensionless coefficients."""

    mass: float = BALL_MASS
    radius: float = BALL_RADIUS
    air_density: float = AIR_DENSITY
    drag_coeff: float = DRAG_COEFF
    magnus: bool = True
    restitution: float = 0.75
    friction: float = 0.6


def _acceleration_for(spin, params):
    # Precompute the constant factors once per flight. Scalar stages avoid
    # allocating short NumPy arrays for every RK4 evaluation.
    wx, wy, wz = map(float, spin)
    aerodynamic = 0.5 * params.air_density * pi * params.radius**2 / params.mass
    drag = aerodynamic * params.drag_coeff
    spin_speed = params.radius * sqrt(wx * wx + wy * wy + wz * wz)
    if params.magnus and spin_speed > 0:
        def evaluate(vx, vy, vz):
            speed_sq = vx * vx + vy * vy + vz * vz
            speed = sqrt(speed_sq)
            damping = -drag * speed
            cx = wy * vz - wz * vy
            cy = wz * vx - wx * vz
            cz = wx * vy - wy * vx
            cross_norm = sqrt(cx * cx + cy * cy + cz * cz)
            lift = (
                aerodynamic * speed_sq / ((2 + speed / spin_speed) * cross_norm)
                if cross_norm else 0.0
            )
            return damping * vx + lift * cx, damping * vy + lift * cy, damping * vz + lift * cz - G
    else:
        def evaluate(vx, vy, vz):
            damping = -drag * sqrt(vx * vx + vy * vy + vz * vz)
            return damping * vx, damping * vy, damping * vz - G

    return evaluate


def acceleration(vel, spin, params) -> np.ndarray:
    """Return acceleration in m/s² for velocity in m/s and spin in rad/s."""
    return np.array(_acceleration_for(spin, params)(*map(float, vel)), dtype=np.float64)


def _interpolate(p0, v0, p1, v1, h, fraction):
    """Interpolate position and its derivative over one RK4 step."""
    slope = (p1 - p0) / h
    quadratic = 3 * slope - 2 * v0 - v1
    cubic = v0 + v1 - 2 * slope
    s = fraction
    position = p0 + h * s * (v0 + s * (quadratic + s * cubic))
    velocity = v0 + s * (2 * quadratic + 3 * s * cubic)
    return position, velocity


def _crossing_fraction(p0, v0, p1, v1, h, level):
    """Find the fraction of one step at which a coordinate reaches level."""
    if p1 == level:
        return 1.0
    if p0 == level and v0 * (p1 - level) >= 0:
        return 0.0
    low = 0.0
    if p0 == level:
        # A step starting at ground can contain both takeoff and landing.
        low = np.finfo(float).eps
    return brentq(
        lambda fraction: _interpolate(p0 - level, v0, p1 - level, v1, h, fraction)[0],
        low, 1.0,
    )


def simulate_flight(pos0, vel0, spin, params, dt=1e-3, t_max=10.0, stop_at_ground=True):
    """Integrate positions in metres and velocities in m/s at times in seconds."""
    if dt <= 0 or t_max < 0:
        raise ValueError("dt must be positive and t_max must be nonnegative")

    x, y, z = map(float, pos0)
    vx, vy, vz = map(float, vel0)
    radius = params.radius
    times = [0.0]
    positions = [(x, y, z)]
    velocities = [(vx, vy, vz)]
    evaluate = _acceleration_for(spin, params)
    time = 0.0
    step = 0
    while time < t_max:
        if stop_at_ground and z <= radius and vz <= 0:
            break

        step += 1
        next_time = min(step * dt, t_max)
        h = next_time - time
        half = h / 2
        ax1, ay1, az1 = evaluate(vx, vy, vz)
        vx2, vy2, vz2 = vx + half * ax1, vy + half * ay1, vz + half * az1
        ax2, ay2, az2 = evaluate(vx2, vy2, vz2)
        vx3, vy3, vz3 = vx + half * ax2, vy + half * ay2, vz + half * az2
        ax3, ay3, az3 = evaluate(vx3, vy3, vz3)
        vx4, vy4, vz4 = vx + h * ax3, vy + h * ay3, vz + h * az3
        ax4, ay4, az4 = evaluate(vx4, vy4, vz4)
        sixth = h / 6
        nx = x + sixth * (vx + 2 * (vx2 + vx3) + vx4)
        ny = y + sixth * (vy + 2 * (vy2 + vy3) + vy4)
        nz = z + sixth * (vz + 2 * (vz2 + vz3) + vz4)
        nvx = vx + sixth * (ax1 + 2 * (ax2 + ax3) + ax4)
        nvy = vy + sixth * (ay1 + 2 * (ay2 + ay3) + ay4)
        nvz = vz + sixth * (az1 + 2 * (az2 + az3) + az4)

        if stop_at_ground and nz <= radius:
            fraction = _crossing_fraction(z, vz, nz, nvz, h, radius)
            pos, vel = _interpolate(
                np.array([x, y, z]), np.array([vx, vy, vz]),
                np.array([nx, ny, nz]), np.array([nvx, nvy, nvz]), h, fraction,
            )
            pos[2] = radius
            times.append(time + fraction * h)
            positions.append(pos)
            velocities.append(vel)
            break

        x, y, z = nx, ny, nz
        vx, vy, vz = nvx, nvy, nvz
        time = next_time
        times.append(time)
        positions.append((x, y, z))
        velocities.append((vx, vy, vz))

    return np.asarray(times), np.asarray(positions), np.asarray(velocities)


def bounce(vel_in, spin_in, params):
    """Return rebound velocity in m/s and angular velocity in rad/s."""
    vel = np.array(vel_in, dtype=np.float64, copy=True)
    spin = np.array(spin_in, dtype=np.float64, copy=True)
    vel[2] *= -params.restitution
    if params.friction == 0:
        return vel, spin

    arm = np.array([0.0, 0.0, -params.radius])
    slip = vel[:2] + np.cross(spin, arm)[:2]
    speed = np.linalg.norm(slip)
    if speed:
        impulse = min(
            params.friction * (1 + params.restitution) * abs(vel_in[2]),
            (2 / 7) * speed,
        )
        delta = -impulse * slip / speed
        vel[:2] += delta
        spin += (5 / (2 * params.radius**2)) * np.cross(arm, [*delta, 0.0])
    return vel, spin
