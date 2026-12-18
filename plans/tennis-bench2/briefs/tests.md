Write tests for interface.md in these files:
- tests/test_hybrid.py
- tests/test_physics_regression.py
- tests/test_lift_reconstruct.py
- tests/test_bench.py
- tests/test_call_metrics.py

Read the tennis3d modules first. CPU only (torch CPU is installed), no network. Expected values come from your own
reasoning or hand construction, never from running the code under test. Run Python in subprocesses without `-I`
(the container relies on PYTHONPATH).

tests/test_call_metrics.py (hand-built Events and bounce lists)
- A bounce in, predicted in: correct.
- A bounce 5 cm outside the singles sideline, predicted 10 cm inside it: wrong, and counted as close.
- An unmatched true bounce (no prediction within 2 m): wrong.
- A bounce with is_in None: not scored.
- A bounce 1 m from every line: not close.
- Use the court constants from tennis3d.court.

tests/test_hybrid.py
- Noise-free rally (standard recipe from interface.md, a seed of your choice, all observe noise 0), with the true Camera
  passed to `fit_rally` and `init_xyz` = the true xyz: the result is within 1 cm RMSE of the truth.
- Count optimiser calls by wrapping `tennis3d.physics_fit.least_squares` with monkeypatch: guided needs fewer calls than
  `init_xyz=None` on the same rally. That is the speed claim, without wall-clock timing.
- `init_xyz` = truth + 0.3 m constant offset on every frame: still within 5 cm RMSE of the truth, and
  `FIT_STATS["guided"] > 0`.
- `init_xyz` all NaN: output equal (atol 1e-9) to the run with `init_xyz=None`, and `FIT_STATS["guided"] == 0`.
- `init_xyz` = 50 m off: no worse than 1.2 × the RMSE of `init_xyz=None`, plus 1 cm. This tests the fallback.
- `init_xyz=None` gives the same output as the call with no keyword. Run it twice; the result must be identical.
- `hybrid.reconstruct` refuses a Camera (ValueError).
- With a tiny untrained LiftNet (d_model 32, 1 layer) on keypoint input, it returns (N, 3) and its RMSE is within
  1.2 × B's RMSE + 2 cm on a REALISTIC rally. This works because the fallback covers a bad network.
- Keep the file under 4 minutes.

tests/test_physics_regression.py
- Rally seed 11029, REALISTIC noise, standard recipe. `physics_fit.reconstruct` with the court keypoints, `img_size`,
  `net_kp_uv` and `hit_times` from obs. RMSE against `rally.xyz` must be below 0.25 m.
  - The lead measured 0.116 m with the current code and 0.658 m with the code before PR #5 (6f763de), on ARM and x86.
  - Say so in a comment. Do not tighten the bound.

tests/test_lift_reconstruct.py
- A stub nn.Module that returns all ones (B, N, 3) and has one parameter. `lift.reconstruct` with keypoints returns
  `TARGET_SCALE` in metres on every frame from the first hit on, and NaN before it.

tests/test_bench.py
- Train a tiny checkpoint with `lift.train` (steps 2, batch 2, workers 0, cpu, d_model 32, layers 1, heads 2) in tmp_path.
- `python -m tennis3d.bench --ckpt it --n 2 --seed 5 --out tmp --procs 1 --conditions quick` exits 0.
  - `summary.md` has rows B, C, H.
  - `results.json` has the documented structure; index it by the documented keys and do not search it recursively.
  - Each rally's `call_accuracy` `n` and `close_n` match that rally's scored and close true bounces.
  - Each method's `summary.call_accuracy` equals the sum over its rallies.
  (An earlier version of this test counted every call-shaped dict anywhere in the file, so it also counted the summaries and failed a correct
  implementation. Do not do that.)
- Allow up to 6 minutes.
