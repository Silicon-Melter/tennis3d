"""Rally realism: net clearance and return-contact height. 100 seeded rallies."""

import numpy as np
import pytest

from tennis3d.metrics import net_crossings
from tennis3d.physics import BALL_RADIUS
from tennis3d.rally import generate_rally


@pytest.fixture(scope="module")
def rallies():
    return [generate_rally(np.random.default_rng(7000 + s)) for s in range(100)]


def _hits(rally):
    return [e for e in rally.events if e.kind == "hit"]


def test_net_clearance(rallies):
    clearances = np.array([
        c for r in rallies for _, _, c in net_crossings(r.xyz, r.t)
    ])
    assert len(clearances) >= 100
    assert 0.7 <= np.median(clearances) <= 1.6
    # Planned clearance is at least BALL_RADIUS + 0.05; allow for sampling between frames.
    assert clearances.min() >= BALL_RADIUS + 0.05 - 0.03


def test_return_contact_height(rallies):
    heights = np.array([e.xyz[2] for r in rallies for e in _hits(r)[1:]])
    assert len(heights) >= 100
    assert 0.8 <= np.median(heights) <= 1.25
    assert np.mean((heights >= 0.5) & (heights <= 1.6)) >= 0.85


def test_still_deterministic():
    a = generate_rally(np.random.default_rng(31))
    b = generate_rally(np.random.default_rng(31))
    np.testing.assert_array_equal(a.t, b.t)
    np.testing.assert_array_equal(a.xyz, b.xyz)
    np.testing.assert_array_equal(a.vel, b.vel)
    assert [e.kind for e in a.events] == [e.kind for e in b.events]
    assert [e.frame for e in a.events] == [e.frame for e in b.events]


def test_post_hit_speed_is_plausible(rallies):
    speeds = []
    for r in rallies:
        for e in _hits(r):
            i = min(int(np.searchsorted(r.t, e.time)), len(r.t) - 1)
            speeds.append(np.linalg.norm(r.vel[i]))
    assert len(speeds) >= 200
    assert np.percentile(speeds, 95) < 60
