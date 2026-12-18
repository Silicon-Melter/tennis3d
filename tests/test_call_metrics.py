"""In/out call accuracy on hand-placed bounces (tennis3d.metrics.call_accuracy)."""

import numpy as np

from tennis3d.court import HALF_LENGTH, SINGLES_HALF_WIDTH
from tennis3d.metrics import call_accuracy
from tennis3d.rally import Event


def bounce(x, y, is_in):
    return Event("bounce", 1.0, 50, np.array([x, y, 0.0]), is_in)


def pred(*points):
    return np.array(points, dtype=float).reshape(-1, 2)


def counts(result):
    return tuple(result[k] for k in ("n", "correct", "close_n", "close_correct"))


def test_in_bounce_predicted_in_is_correct_and_not_close():
    result = call_accuracy(pred((0.5, 8.0)), [bounce(0.5, 8.0, True)])
    assert counts(result) == (1, 1, 0, 0)


def test_out_bounce_predicted_in_is_wrong_and_close():
    # 5 cm outside the singles sideline, predicted 10 cm inside it.
    x_true = SINGLES_HALF_WIDTH + 0.05
    x_pred = SINGLES_HALF_WIDTH - 0.10
    result = call_accuracy(pred((x_pred, 8.0)), [bounce(x_true, 8.0, False)])
    assert counts(result) == (1, 0, 1, 0)


def test_out_bounce_predicted_out_far_from_line_is_correct_and_not_close():
    # 0.3 m outside the line is not within 0.25 m.
    result = call_accuracy(
        pred((SINGLES_HALF_WIDTH + 0.4, 8.0)), [bounce(SINGLES_HALF_WIDTH + 0.3, 8.0, False)])
    assert counts(result) == (1, 1, 0, 0)


def test_close_to_baseline_counts_as_close_and_correct():
    y = -(HALF_LENGTH + 0.1)
    result = call_accuracy(pred((0.0, y - 0.3)), [bounce(0.0, y, False)])
    assert counts(result) == (1, 1, 1, 1)


def test_unmatched_bounce_is_wrong():
    # The only prediction is 3 m from the true bounce, beyond the 2 m matching distance.
    result = call_accuracy(pred((0.0, 11.0)), [bounce(0.0, 8.0, True)])
    assert counts(result) == (1, 0, 0, 0)


def test_no_predictions_is_wrong():
    result = call_accuracy(np.zeros((0, 2)), [bounce(0.0, 8.0, True)])
    assert counts(result) == (1, 0, 0, 0)


def test_unscored_bounce_is_skipped():
    events = [bounce(0.0, 8.0, None), Event("hit", 0.5, 25, np.array([0.0, -11.0, 1.0]), None)]
    result = call_accuracy(pred((0.0, 8.0)), events)
    assert counts(result) == (0, 0, 0, 0)


def test_unscored_bounce_does_not_affect_scored_ones():
    events = [bounce(0.0, 8.0, None), bounce(1.0, -7.0, True)]
    result = call_accuracy(pred((1.0, -7.0)), events)
    assert counts(result) == (1, 1, 0, 0)


def test_one_metre_from_every_line_is_not_close():
    x, y = SINGLES_HALF_WIDTH - 1.0, HALF_LENGTH - 1.0
    result = call_accuracy(pred((x, y)), [bounce(x, y, True)])
    assert counts(result) == (1, 1, 0, 0)


def test_matching_is_one_to_one():
    # Two true bounces, one prediction near both: only one can be matched.
    events = [bounce(0.0, 8.0, True), bounce(0.5, 8.0, True)]
    result = call_accuracy(pred((0.2, 8.0)), events)
    assert result["n"] == 2
    assert result["correct"] == 1


def test_mixed_counts():
    events = [
        bounce(0.0, 8.0, True),                           # in, matched, correct
        bounce(SINGLES_HALF_WIDTH + 0.05, -8.0, False),   # close out, predicted in: wrong
        bounce(2.0, 9.0, None),                           # not scored
    ]
    predicted = pred((0.0, 8.0), (SINGLES_HALF_WIDTH - 0.10, -8.0), (2.0, 9.0))
    assert counts(call_accuracy(predicted, events)) == (2, 1, 1, 0)
