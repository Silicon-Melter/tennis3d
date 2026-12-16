"""Tennis court geometry in metres."""

import numpy as np

from .physics import BALL_RADIUS

HALF_LENGTH = 11.885
DOUBLES_HALF_WIDTH = 5.485
SINGLES_HALF_WIDTH = 4.115
SERVICE_LINE_Y = 6.40
NET_HEIGHT_CENTER = 0.914
NET_HEIGHT_POST = 1.07
NET_POST_X = 6.40

COURT_KEYPOINTS_3D = np.array([
    [-DOUBLES_HALF_WIDTH, HALF_LENGTH, 0],
    [DOUBLES_HALF_WIDTH, HALF_LENGTH, 0],
    [-DOUBLES_HALF_WIDTH, -HALF_LENGTH, 0],
    [DOUBLES_HALF_WIDTH, -HALF_LENGTH, 0],
    [-SINGLES_HALF_WIDTH, HALF_LENGTH, 0],
    [SINGLES_HALF_WIDTH, HALF_LENGTH, 0],
    [-SINGLES_HALF_WIDTH, -HALF_LENGTH, 0],
    [SINGLES_HALF_WIDTH, -HALF_LENGTH, 0],
    [-SINGLES_HALF_WIDTH, SERVICE_LINE_Y, 0],
    [SINGLES_HALF_WIDTH, SERVICE_LINE_Y, 0],
    [-SINGLES_HALF_WIDTH, -SERVICE_LINE_Y, 0],
    [SINGLES_HALF_WIDTH, -SERVICE_LINE_Y, 0],
    [0, SERVICE_LINE_Y, 0],
    [0, -SERVICE_LINE_Y, 0],
], dtype=np.float64)

NET_TOP_POINTS_3D = np.array([
    [-NET_POST_X, 0, NET_HEIGHT_POST],
    [NET_POST_X, 0, NET_HEIGHT_POST],
    [0, 0, NET_HEIGHT_CENTER],
], dtype=np.float64)


def net_height(x: float | np.ndarray) -> float | np.ndarray:
    """Return the net height in metres at the given lateral position in metres."""
    x = np.asarray(x, dtype=np.float64)
    height = NET_HEIGHT_CENTER + (
        (NET_HEIGHT_POST - NET_HEIGHT_CENTER)
        * np.minimum(np.abs(x), NET_POST_X) / NET_POST_X
    )
    return float(height) if x.ndim == 0 else height


def is_in(bounce_xy, receiving_side: int) -> bool:
    """Check a ball centre in metres against the receiving singles court."""
    x, y = bounce_xy
    return bool(
        np.sign(y) == receiving_side
        and abs(x) <= SINGLES_HALF_WIDTH + BALL_RADIUS
        and abs(y) <= HALF_LENGTH + BALL_RADIUS
    )
