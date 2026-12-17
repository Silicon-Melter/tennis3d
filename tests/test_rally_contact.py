import numpy as np
import pytest

from tennis3d.court import HALF_LENGTH, net_height
from tennis3d.physics import BALL_RADIUS
from tennis3d.rally import generate_rally


@pytest.fixture(scope="module")
def rallies():
    return [generate_rally(np.random.default_rng(5000 + s)) for s in range(100)]


def _hits(rally):
    return [e for e in rally.events if e.kind == "hit"]


def test_return_contact_height(rallies):
    heights = np.array([e.xyz[2] for r in rallies for e in _hits(r)[1:]])
    assert len(heights) >= 100
    assert 0.6 <= np.median(heights) <= 1.4
    assert np.mean((heights >= 0.3) & (heights <= 1.6)) >= 0.9


def test_hit_positions_stay_near_court(rallies):
    for r in rallies:
        for e in _hits(r):
            assert abs(e.xyz[1]) <= HALF_LENGTH + 6 + 1e-9
            assert np.all(np.isfinite(e.xyz))


def test_still_deterministic():
    a = generate_rally(np.random.default_rng(31))
    b = generate_rally(np.random.default_rng(31))
    np.testing.assert_array_equal(a.t, b.t)
    np.testing.assert_array_equal(a.xyz, b.xyz)
    np.testing.assert_array_equal(a.vel, b.vel)
    assert [e.kind for e in a.events] == [e.kind for e in b.events]


def test_bounces_on_ground_and_net_cleared(rallies):
    for r in rallies:
        for e in r.events:
            if e.kind == "bounce":
                assert abs(e.xyz[2] - BALL_RADIUS) < 1e-3
        y = r.xyz[:, 1]
        idx = np.nonzero(y[:-1] * y[1:] < 0)[0]
        assert len(idx) == len(_hits(r))
        for i in idx:
            f = y[i] / (y[i] - y[i + 1])
            p = r.xyz[i] + f * (r.xyz[i + 1] - r.xyz[i])
            assert p[2] - net_height(p[0]) >= BALL_RADIUS + 0.05 - 2e-3
