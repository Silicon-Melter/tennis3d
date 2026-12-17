# Interface: tennis-depth (method A: zero-shot monocular depth)

Builds on `tennis3d/` (camera, court, rally, observe, render, metrics, calib, physics_fit). Read them first.
The question method A answers: can an off-the-shelf monocular depth network, applied frame by frame, tell where a
tennis ball is in 3D? We give it every advantage we fairly can and measure it on exact ground truth.

## `tennis3d/depth_baseline.py` (numpy only; must not import torch)
- `ball_depth(depth_map (H,W), uv (2,), radius_px: float, mode="median") -> float`: read the predicted depth at the
  ball. Use the pixels whose centres are within `max(1.5, 1.5 * radius_px)` px of uv, inside the image. `mode` is
  "median", or "near" (the 10th percentile: the ball is in front of its background). NaN if uv is NaN or no pixel
  qualifies.
- `backproject(cam, uv (N,2), z_cam (N,)) -> xyz (N,3)`: the court-frame point on each pixel's ray at camera-frame
  depth z_cam. NaN rows stay NaN.
- `court_plane_depth(cam) -> (H,W)`: camera-frame Z of the ray's intersection with the ground (z = 0), inf where the
  ray misses it. Comes from the camera only, so method A+ may use it fairly (B uses the same camera).
- `court_mask(cam, margin=0.5) -> (H,W) bool`: pixels whose ground point lies inside the doubles court shrunk by
  `margin` m, and not within 1.5 m of the net line (y = 0) in y, so players and the net are mostly excluded.
- `align_scale_shift(pred (H,W), target (H,W), mask (H,W)) -> (s, b)`: least squares `s*pred + b ≈ target` over the
  mask's finite pixels, made robust by two passes: the second drops pixels whose residual is above 3× the first
  pass's median absolute residual.
- `method_a(frames_depth: callable(i) -> (H,W) | iterable, uv (N,2), cam, radius_px (N,), mode="median",
  align=False) -> xyz (N,3)`: for each frame i with finite uv, read `ball_depth`. With `align=True` (A+), first
  rescale the frame's predicted depth with `align_scale_shift` against `court_plane_depth(cam)` on
  `court_mask(cam)`. Then `backproject`. Frames without uv give NaN.
- `ball_radius_px(cam, xyz_est_or_gt (N,3)) -> (N,)`: `f * BALL_RADIUS / Zc`. The evaluation uses the true position
  here only to choose the read-out window size; state that in the docstring.

## `tennis3d/depth_models.py` (imports torch and transformers lazily, inside functions)
- `MODELS = {"da2-metric-outdoor-large": "depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf",
  "depthpro": "apple/DepthPro-hf"}`.
- `load_model(name, device="cuda", fp16=True) -> DepthModel` with `.predict(rgb uint8 (H,W,3)) -> float32 (H,W)`:
  metric depth in metres as **camera-frame Z**, resized to the input size (bilinear). Use
  AutoImageProcessor / AutoModelForDepthEstimation and the processor's post-processing to the original size.
  Depth Pro: also pass the true focal length if the transformers API accepts it; otherwise say in a docstring that it
  estimates its own.
- `FakeDepthModel(fn)`: wraps `fn(rgb) -> depth` with the same `.predict`, for tests and CPU runs.

## `scripts/setup_gpu_env.sh`
Idempotent: creates `~/.venvs/tennis3d` (python3 -m venv; if venv is unavailable, fall back to
`conda create -p ~/.venvs/tennis3d python=3.12`), installs `requirements.txt` and `requirements-gpu.txt`, then prints
`torch.__version__`, `torch.cuda.is_available()` and the GPU name. Exits non-zero if CUDA is not available.

## `scripts/eval_depth.py`
`python scripts/eval_depth.py --n N --seed S --models a,b --every K --out DIR [--fake]`
- For rally i in range(N): rng = default_rng(S + i); rally = generate_rally(rng); cam = sample_broadcast_camera(rng);
  obs = observe(rally, cam, rng, pix_sigma=1, dropout=0.1, false_pos_rate=0.02, hit_time_jitter=0.005, kp_sigma=1).
- Render every K-th frame with `render.render_background` (rng for texture) + `render_frame` (players on).
- For each model, and each variant {A-median, A-near, A+-median, A+-near}, run `method_a` on the observed uv (the
  noisy tracker output, the same input method B gets) with the **calibrated** camera
  (`calib.calibrate(obs.court_kp_uv, w, h, obs.net_kp_uv)`).
- Method B on the same rallies: `physics_fit.reconstruct` with the court keypoints, the same uv and the hit times.
- Metrics per rally and method, on the evaluated frames from the first hit on: rmse_3d, median |depth error| at the
  ball (camera-Z), median 3D error, coverage. Also, per frame and model, the model's raw depth at the ball versus the
  true ball Z and the true background Z at that pixel (from the renderer's depth map with no ball). This shows
  whether the network sees the ball at all.
- Writes `DIR/results.json` (per rally, per method), `DIR/summary.md` (a table: method × median/p90 RMSE, median depth
  error, coverage, seconds per frame) and `DIR/examples/` (for 2 frames: rgb, true depth, each model's depth as PNG).
  Prints summary.md at the end.
- `--fake` uses a FakeDepthModel that returns the true background depth × 1.1 (CPU, for smoke tests).
