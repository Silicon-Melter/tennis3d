Write tests for interface.md in tests/test_depth_baseline.py and tests/test_eval_depth.py. Read the tennis3d modules
first. Compute expected values with your own geometry in the test (camera projection, ray-plane intersection), never
by calling the code under test for the answer. Tests must run on CPU without network and must not need transformers
or model weights. torch (CPU) is installed but depth_baseline must not import it.

tests/test_depth_baseline.py
- backproject: for random court-frame points in front of a look_at camera, projecting then backprojecting with the
  true camera-frame Z returns the point (1e-9). NaN rows stay NaN.
- court_plane_depth: at several pixels it equals the camera-frame Z of your own ray-ground intersection (1e-6
  relative); inf above the horizon.
- court_mask: a pixel whose ground point is mid-court is True; the surround, the sky and a point 1 m from the net
  line are False.
- align_scale_shift: pred = (target − b)/s for known s, b on a masked region gives back (s, b) within 1e-6; with 10%
  of the mask replaced by wild outliers it still gets within 2%.
- ball_depth: on a synthetic depth map with a small disc of depth 10 on a background of 30, at the disc's centre with
  radius_px 2: mode "near" returns ≈ 10; "median" is between 10 and 30 as the geometry implies; NaN for NaN uv;
  windows clipped at the image border.
- method_a with a fake per-frame depth map equal to the true camera-Z of the ball at its pixel (a constant map per
  frame is fine): recovers the true xyz (1e-6) with align=False; with align=True and maps equal to
  1.25 × court_plane_depth + 0.4 (ball value set accordingly), recovers the true xyz too.
- ball_radius_px matches f·r/Zc.

tests/test_eval_depth.py
- Running `scripts/eval_depth.py --n 2 --seed 0 --models fake --every 10 --out tmp --fake` as a subprocess
  (sys.executable, cwd = repository root) exits 0 within 5 minutes and writes results.json (per rally entries for
  methods including "B" and at least one "A" variant), summary.md (a markdown table) and examples/ with PNGs.
- With the fake model (background depth × 1.1), the A+ variants have a smaller median depth error than the A
  variants (the alignment removes the 10% scale).
- depth_models imports without torch being used at import time: `import tennis3d.depth_models` works, and
  FakeDepthModel(fn).predict(img) returns fn(img) as float32.

Subprocess checks (lessons from the earlier attempt, tennis-depth2)
- The package is not installed in the test container; it is importable only from the repository root. For every
  subprocess that imports tennis3d (the "does not import torch" checks too), run sys.executable WITHOUT `-I`
  (isolated mode ignores PYTHONPATH and the working directory), with cwd = repository root and
  PYTHONPATH = repository root.
- examples/ must contain PNG files directly (not in subfolders); say so in the assertion message.

Image-border case (the earlier attempt crashed on the GPU run with IndexError: a ball centre at v = 719.6 in a
720-row image was rounded to row 720): add a test that calls the code paths reading a depth map at a ball pixel
(ball_depth, method_a, and the eval script's per-frame diagnostic, e.g. by a fake rally or a helper the interface
exposes) with uv at (w - 0.4, h - 0.4) and (-0.4, -0.4) and checks they return finite values or NaN, never raise.
