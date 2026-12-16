import numpy as np
import pytest

from tennis3d.physics import (G, BALL_MASS, BALL_RADIUS, AIR_DENSITY, DRAG_COEFF,
                              BallParams, acceleration, simulate_flight, bounce)

R = BALL_RADIUS
M = BALL_MASS
NOAIR = BallParams(drag_coeff=0.0, magnus=False)
A = np.pi * R ** 2


def test_constants():
    assert G == 9.81 and BALL_MASS == 0.057 and BALL_RADIUS == 0.0335
    assert AIR_DENSITY == 1.21 and DRAG_COEFF == 0.55
    p = BallParams()
    assert p.restitution == 0.75 and p.friction == 0.6 and p.magnus is True


# ---------------- acceleration ----------------
def test_acceleration_gravity_only():
    a = acceleration(np.zeros(3), np.zeros(3), BallParams())
    np.testing.assert_allclose(a, [0, 0, -9.81], atol=1e-12)


def test_acceleration_drag_closed_form():
    v = np.array([0.0, 30.0, 0.0])
    kd = 0.5 * 1.21 * 0.55 * A
    a = acceleration(v, np.zeros(3), BallParams())
    np.testing.assert_allclose(a, [0, -(kd / M) * 30.0 * 30.0, -9.81], rtol=1e-9)


def test_magnus_topspin_points_down_with_closed_form_magnitude():
    p = BallParams(drag_coeff=0.0)
    v = np.array([0.0, 30.0, 0.0])
    w = 200.0
    a = acceleration(v, np.array([-w, 0.0, 0.0]), p)
    cl = 1.0 / (2.0 + 30.0 / (R * w))
    mag = 0.5 * 1.21 * cl * A * 900.0 / M
    np.testing.assert_allclose(a, [0, 0, -9.81 - mag], rtol=1e-9, atol=1e-9)
    b = acceleration(v, np.array([w, 0.0, 0.0]), p)  # backspin: up
    np.testing.assert_allclose(b, [0, 0, -9.81 + mag], rtol=1e-9, atol=1e-9)


def test_magnus_sidespin_direction():
    p = BallParams(drag_coeff=0.0)
    # spin +z, v +y: spin x v = (-w*30, 0, 0)
    a = acceleration(np.array([0, 30.0, 0]), np.array([0, 0, 100.0]), p)
    assert a[0] < 0 and abs(a[1]) < 1e-9 and a[2] == pytest.approx(-9.81, abs=1e-9)


def test_magnus_zero_when_spin_parallel_to_velocity():
    p = BallParams(drag_coeff=0.0)
    a = acceleration(np.array([0, 30.0, 0]), np.array([0, 150.0, 0]), p)
    np.testing.assert_allclose(a, [0, 0, -9.81], atol=1e-9)
    a = acceleration(np.array([0, 30.0, 0]), np.array([0, -150.0, 0]), p)
    np.testing.assert_allclose(a, [0, 0, -9.81], atol=1e-9)


def test_magnus_off_flag():
    a = acceleration(np.array([0, 30.0, 0]), np.array([-200.0, 0, 0]),
                     BallParams(drag_coeff=0.0, magnus=False))
    np.testing.assert_allclose(a, [0, 0, -9.81], atol=1e-12)


# ---------------- flight, no air ----------------
@pytest.mark.parametrize("p0,v0", [
    (np.array([0.0, -11.0, 1.0]), np.array([1.5, 20.0, 4.0])),
    (np.array([2.0, 5.0, 2.5]), np.array([-3.0, -15.0, -2.0])),
    (np.array([0.0, 0.0, 0.5]), np.array([0.0, 0.0, 8.0])),
])
def test_noair_parabola_and_contact(p0, v0):
    t, pos, vel = simulate_flight(p0, v0, np.zeros(3), NOAIR)
    g = np.array([0, 0, -G])
    assert t[0] == 0.0
    np.testing.assert_array_equal(pos[0], p0)
    expected = p0 + np.outer(t, v0) + 0.5 * np.outer(t ** 2, g)
    np.testing.assert_allclose(pos, expected, atol=1e-6)
    np.testing.assert_allclose(vel[:-1], v0 + np.outer(t[:-1], g), atol=1e-6)
    # exact contact
    assert abs(pos[-1, 2] - R) < 1e-9
    assert np.all(pos[:-1, 2] > R)
    t_hit = (v0[2] + np.sqrt(v0[2] ** 2 + 2 * G * (p0[2] - R))) / G
    assert abs(t[-1] - t_hit) < 1e-6
    assert np.all(np.diff(t) > 0)


def test_noair_no_stop_runs_to_tmax():
    t, pos, _ = simulate_flight(np.array([0, 0, 1.0]), np.array([0, 5.0, 0]), np.zeros(3), NOAIR,
                                dt=1e-2, t_max=1.0, stop_at_ground=False)
    assert t[-1] == pytest.approx(1.0, abs=1e-9)
    np.testing.assert_allclose(pos[-1], [0, 5.0, 1.0 - 0.5 * G], atol=1e-6)


# ---------------- drag and magnus ----------------
P0 = np.array([0.0, -10.0, 1.0])
V0 = np.array([0.0, 20.0, 4.0])


def test_drag_shortens_range_and_lowers_top_speed():
    _, p_a, v_a = simulate_flight(P0, V0, np.zeros(3), NOAIR)
    _, p_d, v_d = simulate_flight(P0, V0, np.zeros(3), BallParams(magnus=False))
    assert p_d[-1, 1] < p_a[-1, 1] - 0.5
    top_a = np.linalg.norm(v_a[np.argmax(p_a[:, 2])])
    top_d = np.linalg.norm(v_d[np.argmax(p_d[:, 2])])
    assert top_a == pytest.approx(20.0, abs=0.05)
    assert top_d < top_a - 0.5


def test_topspin_shorter_backspin_longer():
    _, p0, _ = simulate_flight(P0, V0, np.zeros(3), BallParams())
    _, pt, _ = simulate_flight(P0, V0, np.array([-250.0, 0, 0]), BallParams())
    _, pb, _ = simulate_flight(P0, V0, np.array([250.0, 0, 0]), BallParams())
    assert pt[-1, 1] < p0[-1, 1] - 0.1
    assert pb[-1, 1] > p0[-1, 1] + 0.05
    # without magnus, spin is irrelevant
    _, pn, _ = simulate_flight(P0, V0, np.array([-250.0, 0, 0]), BallParams(magnus=False))
    _, pm, _ = simulate_flight(P0, V0, np.zeros(3), BallParams(magnus=False))
    np.testing.assert_allclose(pn[-1], pm[-1], atol=1e-9)


def test_sidespin_deflects_sideways():
    _, p, _ = simulate_flight(P0, V0, np.array([0, 0, 200.0]), BallParams())
    assert p[-1, 0] < -0.05  # spin x v points to -x


# ---------------- bounce ----------------
def ke(v, w):
    return 0.5 * M * np.dot(v, v) + 0.5 * (0.4 * M * R ** 2) * np.dot(w, w)


def test_bounce_vertical_exact():
    v, _ = bounce(np.array([3.0, -1.0, -5.0]), np.array([10.0, 20.0, 30.0]), BallParams())
    assert v[2] == pytest.approx(3.75, abs=1e-12)


def test_bounce_no_friction_unchanged():
    vin, win = np.array([3.0, -1.0, -5.0]), np.array([10.0, 20.0, 30.0])
    v, w = bounce(vin, win, BallParams(friction=0.0))
    np.testing.assert_allclose(v, [3.0, -1.0, 3.75], atol=1e-12)
    np.testing.assert_allclose(w, win, atol=1e-12)


def test_bounce_sliding_hand_case():
    # u = (10,0); J = min(0.6*1.75*1, 2/7*10) = 1.05 (sliding)
    v, w = bounce(np.array([10.0, 0, -1.0]), np.zeros(3), BallParams())
    np.testing.assert_allclose(v, [10.0 - 1.05, 0, 0.75], atol=1e-9)
    np.testing.assert_allclose(w, [0, 5 * 1.05 / (2 * R), 0], rtol=1e-9, atol=1e-9)


def test_bounce_rolling_hand_case():
    # J = 2/7*10 -> v = 10 - 20/7, rolling: w_y = v/r
    v, w = bounce(np.array([10.0, 0, -5.0]), np.zeros(3), BallParams())
    assert v[0] == pytest.approx(10 - 20 / 7, abs=1e-9)
    assert w[1] == pytest.approx(v[0] / R, rel=1e-9)


@pytest.mark.parametrize("vx", [0.5, 1.0, 5.0, 25.0])
@pytest.mark.parametrize("vz", [-0.5, -3.0, -15.0])
def test_nospin_ball_slows_never_reverses(vx, vz):
    v, _ = bounce(np.array([vx, 0.0, vz]), np.zeros(3), BallParams())
    assert 0 < v[0] < vx
    assert v[1] == pytest.approx(0, abs=1e-12)


def test_energy_never_increases_random():
    rng = np.random.default_rng(1)
    for _ in range(500):
        vin = np.array([rng.uniform(-30, 30), rng.uniform(-30, 30), -rng.uniform(0.3, 25)])
        win = rng.uniform(-500, 500, 3)
        p = BallParams(friction=float(rng.choice([0.0, 0.1, 0.6, 1.5, 50.0])))
        v, w = bounce(vin, win, p)
        assert v[2] == pytest.approx(-0.75 * vin[2], rel=1e-12)
        assert ke(v, w) <= ke(vin, win) * (1 + 1e-12) + 1e-12


def test_high_friction_leaves_rolling():
    rng = np.random.default_rng(2)
    for _ in range(200):
        vin = np.array([rng.uniform(-20, 20), rng.uniform(-20, 20), -rng.uniform(0.5, 20)])
        win = rng.uniform(-300, 300, 3)
        v, w = bounce(vin, win, BallParams(friction=100.0))
        contact = v[:2] + np.cross(w, np.array([0, 0, -R]))[:2]
        assert np.linalg.norm(contact) < 1e-8
