# Interface: tennis-bench (hybrid C→B, benchmark, regression tests)

Builds on `tennis3d/` (rally, camera, observe, calib, metrics, physics_fit, lift, lift_data, court). Read them first,
and `scripts/eval_lift.py`: the benchmark generalises it.

## Standard rally recipe (used by the benchmark and the tests)
For seed `s` and noise settings `noise` (a dict of `observe` keyword arguments):
```python
rng = np.random.default_rng(s)
rally = generate_rally(rng)
size = ((1280, 720), (1920, 1080))[rng.integers(2)]
camera = sample_broadcast_camera(rng, *size)
obs = observe(rally, camera, rng, **noise)
```
`REALISTIC = dict(pix_sigma=1, dropout=0.1, false_pos_rate=0.02, hit_time_jitter=0.005, kp_sigma=1)` is the
setting used by `scripts/eval_lift.py`. Methods get only `obs` (detections, confidences, court and net keypoints, hit
times), `rally.fps` and `size`, never the true camera.

## `tennis3d/physics_fit.py`: one new keyword
`fit_rally(uv, conf, cam, fps, hit_times, params=None, *, assume_bounce=True, init_xyz=None)`.
- `init_xyz=None`: behaviour and output exactly as now.
- `init_xyz` (N, 3) in metres, one row per frame, NaN allowed. For each shot (the frames from its hit time to the
  next hit), if at least 6 rows are finite:
  - Build a start state: launch time = the audio hit time. Position and velocity come from a least-squares fit of
    `p(t) = p0 + v0 (t − hit) + ½ g (t − hit)²` (g = (0, 0, −9.81)) to the finite rows of that shot up to and including the
    row with the lowest z (the guessed bounce). If fewer than 6 rows remain, use all finite rows of the shot. Spin = 0.
    Clip to `_fit_shot`'s bounds.
  - Refine from that start with the existing `initial=` path of `_fit_shot`. Use it if the result is not None, its rms is at
    most 3 px, and, when a ground contact is expected before the next hit (the same rule as now), the refined flight
    has that contact.
  - Otherwise fit that shot exactly as without `init_xyz` (the fallback).
  The neighbour-link pass and everything after it are unchanged.
- `reconstruct(...)` gains the same `init_xyz=None` keyword and passes it on.
- New `fit_stats` counter: module-level `FIT_STATS = {"guided": 0, "fallback": 0}`, incremented once per shot
  when `init_xyz` is given (guided = the guess was used). Tests reset it.

## `tennis3d/hybrid.py`
`reconstruct(uv, conf, cam_or_kp, fps, events=None, *, img_size, net_kp_uv, hit_times, model) -> (N, 3)`.
1. Run `lift.reconstruct` (method C) with the same inputs.
2. Calibrate from the keypoints exactly as `physics_fit.reconstruct` does.
3. Return `physics_fit.fit_rally(..., init_xyz=<C output>).xyz`.
`fit(...)` has the same arguments and returns the `FitResult` (for bounces and calls). A Camera instead of keypoints is
refused with ValueError, as in C.

## `tennis3d/metrics.py`: two additions
- `call_accuracy(pred_bounces_xy (M,2), true_events) -> dict`.
  - `true_events` is a list of `rally.Event`. Only bounces whose `is_in` is not None are scored (the first bounce of each shot).
  - Each scored bounce is matched to the nearest predicted bounce within 2 m, one-to-one (reuse `match_bounces`' assignment).
  - The predicted call is `court.is_in(pred_xy, sign(true_y))`. A bounce with no match is a wrong call.
  - `close` = scored bounces whose true xy is within 0.25 m of a singles line:
    `min(| |x| − SINGLES_HALF_WIDTH |, | |y| − HALF_LENGTH |) < 0.25`.
  - Returns `{"n": scored, "correct": k, "close_n": c, "close_correct": kc}`.
- No change to the existing functions.

## `tennis3d/bench.py` (run as `python -m tennis3d.bench`)
`python -m tennis3d.bench --ckpt PATH --n N --seed S --out DIR [--procs P] [--conditions full|quick]`
- Conditions. `full`, each changing one setting from REALISTIC:
  - `realistic`
  - `pix0`, `pix2`, `pix4` (pix_sigma 0, 2, 4)
  - `drop0`, `drop30` (dropout 0, 0.3)
  `quick` is `realistic` only.
- Rallies `S .. S+N−1` with the standard recipe. The same seeds are used under every condition.
- Methods:
  - `B` = `physics_fit.fit_rally` on the keypoint calibration;
  - `C` = `lift.reconstruct`;
  - `H` = `hybrid.fit`.
  Bounces: for B and H, `physics_fit.fitted_bounces`; for C, interior local z minima below 0.15 m (as `eval_lift._lift_bounces`).
- Per rally and method: RMSE (m), bounce errors (m), missed and spurious bounces, call_accuracy, seconds (wall time of that
  method alone, after calibration for B and H is included as in eval_lift).
- Rallies run in parallel over P worker processes (default 4). Each worker sets `torch.set_num_threads(1)` and loads the
  checkpoint once.
- Output:
  - `DIR/results.json` has exactly this structure (other keys may be added only where shown):
    ```
    {"<condition>": {"B": {"rallies": [R, ...], "summary": S},
                     "C": {"rallies": [R, ...], "summary": S},
                     "H": {"rallies": [R, ...], "summary": S, "fit_stats": {"guided": int, "fallback": int}}}}
    ```
    - R is one rally, sorted by seed: `{"seed", "rmse_m" (null if none), "bounce_errors_m": [...], "bounce_missed",
      "bounce_spurious", "call_accuracy": <call_accuracy dict>, "seconds"}`.
    - S is the summary over the rallies: `{"rmse_median_m", "rmse_p90_m", "rmse_max_m", "bounce_median_m",
      "bounce_missed", "bounce_spurious", "call_accuracy": <the four counts summed over the rallies>, "seconds_per_rally"}`.
  - `DIR/summary.md`: one table per condition. Rows are the methods; columns are median, p90 and max RMSE, median bounce error,
    missed bounces, call accuracy (correct/n), close-call accuracy (correct/n), and mean seconds per rally.
  - The H fit_stats totals.
  - The script prints summary.md.
