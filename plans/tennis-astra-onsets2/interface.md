# Interface: tennis-astra-onsets2

Base: branch base/tennis-onsets = tennis-astra-onsets' label_onsets (tennis3d/physics_fit.py) + its hidden tests
(tests/test_label_onsets.py, which must keep passing). Read label_onsets, _fit_window, _fit_shot first.

## `physics_fit.fit_segment(uv, conf, cam, fps, t_start, t_end, params=None) -> ShotFit-like object or None`
- Public wrapper of the single-shot fit label_onsets uses: detections in [t_start, t_end), launch at t_start (±30 ms as now).
- Returns None if fewer than 6 detections or no fit satisfies the launch prior. Otherwise an object with at least
  `.launch` (3,) metres (position at launch), `.cost` (float), `.xyz` (M,3) path at the window's detection times,
  `.contacts` list of (3,) bounce positions in order.
- Launch prior: |launch y| >= 6.0 m and 0.3 <= launch z <= 3.0 m. Seeds: launch points on the first detection's
  camera ray (extended back to the launch time) at |y| in {8, 10, 12, 14} on both court halves, plus the existing seeds;
  keep the best fit that satisfies the prior.

## `physics_fit.segment_ok(xyz (M,3), contacts list of (3,), *, final=False) -> bool`
- The validity rule label_onsets uses, made public: hitter side = sign(xyz[0,1]); the path crosses y=0 exactly once
  (a final segment may instead stop before the net while moving toward it); the first contact, if any, has
  sign(y) == -hitter side; at most one contact before the end. label_onsets must call this function.

## `physics_fit.label_onsets(..., silent_penalty=None, extra_candidates=True)` (signature otherwise unchanged)
- Candidates = onsets plus, when extra_candidates, "track turns": frames where the 3-frame-smoothed image row v
  changes direction after runs of >= 3 frames each way, more than 0.15 s from any onset. A returned turn time is
  the frame time of the turn (frame/fps). Choosing a turn costs silent_penalty (default 3 x hit_penalty) instead of
  hit_penalty.
- Returned values: onsets exactly, or turn frame times. Everything else as before.

## `scripts/run_clip.py`
- Prints each candidate with label hit/other and source onset/turn. results.json gains "hit_sources".
