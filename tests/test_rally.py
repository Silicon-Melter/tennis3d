import numpy as np
import pytest

from tennis3d.court import is_in, net_height
from tennis3d.physics import BALL_RADIUS
from tennis3d.rally import Event, Rally, generate_rally

S, L = 4.115, 11.885


@pytest.fixture(scope="module")
def rallies():
    return [generate_rally(np.random.default_rng(1000 + s)) for s in range(400)]


def _same(a, b):
    np.testing.assert_array_equal(a.t, b.t)
    np.testing.assert_array_equal(a.xyz, b.xyz)
    np.testing.assert_array_equal(a.vel, b.vel)
    np.testing.assert_array_equal(a.spin, b.spin)


def test_determinism_and_difference():
    a = generate_rally(np.random.default_rng(7))
    b = generate_rally(np.random.default_rng(7))
    c = generate_rally(np.random.default_rng(8))
    _same(a, b)
    assert [e.kind for e in a.events] == [e.kind for e in b.events]
    assert a.shot_is_in == b.shot_is_in
    assert a.xyz.shape != c.xyz.shape or not np.array_equal(a.xyz, c.xyz)


def test_time_axis_and_shapes(rallies):
    for r in rallies[:100]:
        n = len(r.t)
        assert r.fps == 50.0
        np.testing.assert_array_equal(r.t, np.arange(n) / r.fps)
        assert r.xyz.shape == (n, 3) and r.vel.shape == (n, 3) and r.spin.shape == (n, 3)


def test_values_finite_and_speed(rallies):
    for r in rallies[:100]:
        assert np.all(np.isfinite(r.xyz)) and np.all(np.isfinite(r.vel)) and np.all(np.isfinite(r.spin))
        assert np.all(np.linalg.norm(r.vel, axis=1) < 75.0)
        assert np.all(r.xyz[:, 2] >= BALL_RADIUS - 1e-3)


def test_events_structure(rallies):
    for r in rallies[:100]:
        times = [e.time for e in r.events]
        assert all(b > a for a, b in zip(times, times[1:]))
        assert r.events[0].kind == "hit"
        for e in r.events:
            assert e.kind in ("hit", "bounce")
            assert 0 <= e.frame < len(r.t)
            assert abs(e.frame - e.time * r.fps) <= 0.5 + 1e-9
            if e.kind == "bounce":
                assert abs(e.xyz[2] - BALL_RADIUS) < 1e-3
                assert e.is_in in (True, False)
        n_hits = sum(e.kind == "hit" for e in r.events)
        assert 2 <= n_hits <= 6
        assert len(r.shot_is_in) == n_hits


def test_first_hitter_and_alternation(rallies):
    for r in rallies[:100]:
        hits = [e for e in r.events if e.kind == "hit"]
        h0 = hits[0].xyz
        assert -13 <= h0[1] <= -11 and -3 <= h0[0] <= 3 and 0.4 - 1e-6 <= h0[2] <= 1.6 + 1e-6
        sides = [np.sign(h.xyz[1]) for h in hits]
        assert all(sides[i] == -sides[i + 1] for i in range(len(sides) - 1))


def test_events_agree_with_is_in(rallies):
    for r in rallies[:100]:
        hits = [e for e in r.events if e.kind == "hit"]
        for k, h in enumerate(hits):
            first = next(e for e in r.events if e.kind == "bounce" and e.time > h.time)
            side = -int(np.sign(h.xyz[1]))
            expected = bool(is_in(first.xyz[:2], side))
            assert first.is_in == expected
            assert r.shot_is_in[k] == expected


def test_in_shots_land_inside_with_margin(rallies):
    for r in rallies[:100]:
        hits = [e for e in r.events if e.kind == "hit"]
        for k, h in enumerate(hits):
            if not r.shot_is_in[k]:
                continue
            first = next(e for e in r.events if e.kind == "bounce" and e.time > h.time)
            x, y = first.xyz[:2]
            assert abs(x) <= S - 0.3 + 0.06
            assert abs(y) <= L - 0.3 + 0.06
            assert np.sign(y) == -np.sign(h.xyz[1])


def test_net_clearance(rallies):
    for r in rallies[:100]:
        hits = [e for e in r.events if e.kind == "hit"]
        y = r.xyz[:, 1]
        idx = np.nonzero(y[:-1] * y[1:] < 0)[0]
        assert len(idx) == len(hits)
        for i in idx:
            f = y[i] / (y[i] - y[i + 1])
            p = r.xyz[i] + f * (r.xyz[i + 1] - r.xyz[i])
            # linear interpolation of a parabola underestimates by <= g dt^2/8 ~ 5e-4
            assert p[2] - net_height(p[0]) >= BALL_RADIUS + 0.05 - 2e-3


def test_out_rate_and_nonfinal_in(rallies):
    finals = [r.shot_is_in[-1] for r in rallies]
    out_rate = 1.0 - np.mean(finals)
    assert abs(out_rate - 0.1) <= 0.05
    for r in rallies:
        assert all(r.shot_is_in[:-1])


def test_rally_ends_after_final_shot(rallies):
    for r in rallies[:100]:
        last_hit = [h for h in r.events if h.kind == "hit"][-1]
        after = [e for e in r.events if e.kind == "bounce" and e.time > last_hit.time]
        assert 1 <= len(after) <= 2
        assert r.t[-1] >= after[0].time
