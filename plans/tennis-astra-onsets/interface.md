# Interface: tennis-astra-onsets

Builds on `tennis3d/physics_fit.py` (fit_rally, ShotFit, FitResult, fitted_bounces) and `scripts/run_clip.py`. Read them first.

## `physics_fit.label_onsets(uv (N,2), conf (N,), cam: Camera, fps, onsets (K,), params=None, *, hit_penalty=None, max_shot_s=3.0) -> np.ndarray`
- Returns the sorted subset of `onsets` (seconds, frame i at i/fps) that are racket hits. Every returned value is an
  element of `onsets` exactly (no snapping, no new times).
- A candidate segment is two onsets a < b with b - a <= max_shot_s. Its cost is the robust reprojection cost of the
  best single-shot physics fit (as fit_rally fits one shot: launch at a, at most one bounce) to the detections in
  [a, b). The segment is INVALID (infinite cost) if:
  - it has fewer than 6 detections, or
  - the fitted path does not cross the net plane y = 0 exactly once between its first and last detection, or
  - its fitted bounce (if any) is on the hitter's side of the net.
- The last hit's segment runs from that onset to the last detection, same rules except the crossing may be
  missing if the track ends before the net.
- Detections before the first returned hit are ignored (the serve toss).
- Choose the subset minimising the sum of segment costs + hit_penalty per hit, by dynamic programming over the
  sorted onsets (O(K * onsets per max_shot_s) fits). Default hit_penalty: a value the coder documents, scaled
  by the track's pixel_noise.
- Empty or all-NaN input -> empty array. Fewer than 2 onsets -> return the onsets that start a valid segment.
- Deterministic: same input, same output.

## `scripts/run_clip.py`
- Default hit source: `audio_hits` onsets labelled by `label_onsets` (source "audio+physics").
- `--hits` (manual) unchanged. New flag `--audio-hits` = the old raw-onset behaviour (source "audio").
- Print each onset with its label: `hit` or `other`. results.json gains `"onsets"` (all) and keeps `"hit_times"`.
