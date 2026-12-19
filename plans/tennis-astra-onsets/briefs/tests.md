Write tests for interface.md in tests/test_label_onsets.py. Read tennis3d/physics_fit.py, sim.py, rally.py, camera.py, render.py,
tests/test_physics_regression.py and tests/test_run_clip.py (fixture style) first. CPU only. Expected values come from your own
construction (the simulator's true events), never from the code under test.

- Simulated rallies: generate_rally, 3 fixed seeds, n_shots (3, 5), fps 25 and 50; camera from sample_broadcast_camera with a
  fixed seed (camera behind the -y baseline). uv = projection of the true xyz + 1 px Gaussian noise, 10% of frames NaN.
  onsets = true hit times + true bounce times + 2 random times inside flights (at least 0.15 s from any event), all with 3 ms
  jitter. Assert: every true hit after the first is returned (within 10 ms of the true time); no bounce or random onset is
  returned; the first hit may or may not be returned.
- Order invariance: shuffled onsets give the same result.
- Every returned value is an element of the input onsets.
- Edge cases: empty onsets -> empty; all-NaN uv -> empty.
- A pair-level case: two shots built by hand from the simulator (a far-side hit, near bounce, near hit, far bounce): the near
  bounce onset is not returned even though the ball's image row is lowest there.
- run_clip end to end: a rendered 3-shot clip (as in test_run_clip) whose WAV has clicks at hits AND bounces, no --hits: the
  JSON hit_times match the true hits after the first within 0.05 s, with no bounce times; with --audio-hits the bounce times are
  present. Allow 10 minutes for this test.
Keep the whole file under 10 minutes on 4 CPU cores.
