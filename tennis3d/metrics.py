"""Metrics for monocular tennis-ball reconstruction."""

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from .court import HALF_LENGTH, SINGLES_HALF_WIDTH, is_in, net_height


def rmse_3d(pred, gt) -> float:
    """Return root mean squared Euclidean position error in metres on finite predicted frames."""
    pred = np.asarray(pred)
    valid = np.isfinite(pred).all(axis=1)
    if not valid.any():
        return float("nan")
    errors = pred[valid] - np.asarray(gt)[valid]
    return float(np.sqrt(np.mean(np.sum(errors**2, axis=1))))


def coverage(pred) -> float:
    """Return the fraction of frames with three finite position coordinates."""
    valid = np.isfinite(pred).all(axis=1)
    return float(np.mean(valid)) if len(valid) else float("nan")


def _assign_bounces(pred_xy, gt_xy, max_dist):
    """Match (M, 2) predictions to (K, 2) truths and return indices and distances in metres."""
    distances = cdist(pred_xy, gt_xy)
    rows, cols = linear_sum_assignment(distances)
    errors = distances[rows, cols]
    keep = errors <= max_dist
    return rows[keep], cols[keep], errors[keep]


def match_bounces(pred_xy, gt_xy, max_dist=2.0):
    """Match bounce positions in metres and return distances, misses and spurious counts."""
    pred_xy = np.asarray(pred_xy, dtype=np.float64).reshape(-1, 2)
    gt_xy = np.asarray(gt_xy, dtype=np.float64).reshape(-1, 2)
    _, _, errors = _assign_bounces(pred_xy, gt_xy, max_dist)
    return errors, len(gt_xy) - len(errors), len(pred_xy) - len(errors)


def call_accuracy(pred_bounces_xy, true_events) -> dict:
    """Count correct calls for labeled bounce events, including those near a line.

    Predicted (M, 2) and true bounce positions are in metres. A scored event
    needs a match within 2 m to count as correct. Close calls are within
    0.25 m of a singles sideline or baseline.
    """
    scored = [
        event for event in true_events if event.kind == "bounce" and event.is_in is not None
    ]
    pred_xy = np.asarray(pred_bounces_xy, dtype=np.float64).reshape(-1, 2)
    true_xy = np.asarray([event.xyz[:2] for event in scored], dtype=np.float64).reshape(-1, 2)
    rows, cols, _ = _assign_bounces(pred_xy, true_xy, 2.0)
    line_distances = np.abs(np.abs(true_xy) - [SINGLES_HALF_WIDTH, HALF_LENGTH])
    close = line_distances.min(axis=1) < 0.25
    correct = np.zeros(len(scored), dtype=bool)
    for row, col in zip(rows, cols):
        correct[col] = is_in(pred_xy[row], np.sign(true_xy[col, 1])) == scored[col].is_in
    return {
        "n": len(scored), "correct": int(correct.sum()),
        "close_n": int(close.sum()), "close_correct": int((close & correct).sum()),
    }


def inout_accuracy(pred_calls, gt_calls) -> float:
    """Return the fraction of matching in/out calls."""
    matches = np.asarray(pred_calls) == np.asarray(gt_calls)
    return float(np.mean(matches)) if np.size(matches) else float("nan")


def net_crossings(xyz, t) -> list[tuple[float, float, float]]:
    """Return crossing times in seconds, lateral positions and ball-centre clearances in metres."""
    xyz = np.asarray(xyz)
    t = np.asarray(t)
    crossings = []
    previous = None
    for i, point in enumerate(xyz):
        if not np.isfinite(point).all() or not np.isfinite(t[i]):
            previous = None
            continue
        y = point[1]
        if y == 0:
            continue
        if previous is not None and np.sign(y) != np.sign(xyz[previous, 1]):
            left = xyz[previous]
            if i - previous == 1:
                fraction = -left[1] / (y - left[1])
                x, _, z = left + fraction * (point - left)
                time = t[previous] + fraction * (t[i] - t[previous])
            else:
                time = t[previous + 1]
                x, _, z = xyz[previous + 1]
            crossings.append((float(time), float(x), float(z - net_height(x))))
        previous = i
    return crossings


def summarize(pred_xyz, gt: dict, pred_bounces_xy=None) -> dict:
    """Summarize reconstruction coverage, bounce counts, and position and clearance errors in metres."""
    mean_bounce_error = float("nan")
    missed = spurious = 0
    if pred_bounces_xy is not None:
        gt_bounces = gt["event_xyz"][gt["event_kind"] == "bounce", :2]
        errors, missed, spurious = match_bounces(pred_bounces_xy, gt_bounces)
        if len(errors):
            mean_bounce_error = float(np.mean(errors))

    actual = net_crossings(gt["xyz_gt"], gt["t"])
    predicted = net_crossings(pred_xyz, gt["t"])
    mean_net_error = float("nan")
    if actual and predicted:
        predicted_times, _, predicted_clearances = np.asarray(predicted).T
        errors = [
            abs(clearance - predicted_clearances[np.argmin(np.abs(predicted_times - time))])
            for time, _, clearance in actual
        ]
        mean_net_error = float(np.mean(errors))

    return {
        "rmse_m": rmse_3d(pred_xyz, gt["xyz_gt"]),
        "coverage": coverage(pred_xyz),
        "bounce_err_m_mean": mean_bounce_error,
        "bounce_missed": missed,
        "bounce_spurious": spurious,
        "netclear_err_m_mean": mean_net_error,
    }
