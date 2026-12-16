import numpy as np
import pytest

from tennis3d.court import (COURT_KEYPOINTS_3D, NET_TOP_POINTS_3D, is_in,
                            net_height, HALF_LENGTH, SINGLES_HALF_WIDTH)

D, S, L, SV = 5.485, 4.115, 11.885, 6.40

EXPECTED_KP = np.array([
    [-D, L, 0], [D, L, 0],
    [-D, -L, 0], [D, -L, 0],
    [-S, L, 0], [S, L, 0],
    [-S, -L, 0], [S, -L, 0],
    [-S, SV, 0], [S, SV, 0],
    [-S, -SV, 0], [S, -SV, 0],
    [0, SV, 0], [0, -SV, 0],
], dtype=float)


def test_constants():
    assert HALF_LENGTH == 11.885
    assert SINGLES_HALF_WIDTH == 4.115


def test_keypoints_order_and_values():
    kp = np.asarray(COURT_KEYPOINTS_3D)
    assert kp.shape == (14, 3)
    np.testing.assert_allclose(kp, EXPECTED_KP, atol=1e-12)
    assert np.all(kp[:, 2] == 0)


def test_net_top_points():
    n = np.asarray(NET_TOP_POINTS_3D)
    assert n.shape == (3, 3)
    np.testing.assert_allclose(n, [[-6.40, 0, 1.07], [6.40, 0, 1.07], [0, 0, 0.914]], atol=1e-12)


@pytest.mark.parametrize("x,h", [(0.0, 0.914), (6.40, 1.07), (-6.40, 1.07), (10.0, 1.07), (-10.0, 1.07),
                                 (3.2, 0.914 + 0.156 / 2), (-3.2, 0.914 + 0.156 / 2)])
def test_net_height(x, h):
    assert net_height(x) == pytest.approx(h, abs=1e-12)


def test_net_height_array():
    out = net_height(np.array([0.0, 6.4, -10.0, 3.2]))
    np.testing.assert_allclose(out, [0.914, 1.07, 1.07, 0.992], atol=1e-12)


def test_is_in_far_centre():
    assert is_in(np.array([0.0, 6.0]), +1)
    assert is_in(np.array([1.0, 11.0]), +1)


def test_is_in_sideline_tolerance():
    assert is_in(np.array([S + 0.03, 5.0]), +1)
    assert not is_in(np.array([S + 0.04, 5.0]), +1)
    assert is_in(np.array([-(S + 0.03), 5.0]), +1)
    assert not is_in(np.array([-(S + 0.04), 5.0]), +1)


def test_is_in_baseline_tolerance():
    assert is_in(np.array([0.0, 11.9]), +1)
    assert not is_in(np.array([0.0, 11.95]), +1)


def test_is_in_wrong_side_of_net():
    assert not is_in(np.array([0.0, -6.0]), +1)
    assert not is_in(np.array([0.0, 6.0]), -1)


def test_is_in_near_side_mirrored():
    assert is_in(np.array([0.0, -6.0]), -1)
    assert is_in(np.array([S + 0.03, -5.0]), -1)
    assert not is_in(np.array([S + 0.04, -5.0]), -1)
    assert is_in(np.array([0.0, -11.9]), -1)
    assert not is_in(np.array([0.0, -11.95]), -1)
