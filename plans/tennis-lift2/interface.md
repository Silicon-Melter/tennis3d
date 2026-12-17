# Interface: tennis-lift (method C: learned 2D-to-3D lifting, trained only on synthetic rallies)

Builds on `tennis3d/` (rally, camera, observe, metrics, calib). Read them first. Same idea as SynthNet (MMSports'24) and
Kienzle et al. (WACV'26): a small network turns a 2D ball track plus camera context into 3D, trained only on simulated
rallies. It gets the same inputs as method B: the noisy track, its confidences, the 14 court and 3 net keypoints in
the image, and the audio hit times. It never sees the true camera.

## `tennis3d/lift_data.py` (numpy only)
`FEATURES = 9 + 34` per frame, in this order:
- `u, v` of the detection, divided by the image width (both), then minus (0.5, 0.5·h/w); 0 where missing
- `conf` (0 where missing), `observed` (1/0)
- `t` in seconds from the first audio hit time, divided by 10
- `since_hit`, `to_hit`: seconds since the latest and until the next audio hit time, clipped to [0, 3], divided by 3
- `fps / 100`
- `h / w`
- the 14 court and 3 net keypoints in the image (34 numbers), normalised like u, v, the same on every frame.

`make_features(uv (N,2), conf (N,), court_kp_uv (14,2), net_kp_uv (3,2), hit_times (H,), fps, img_size (w,h))
-> float32 (N, FEATURES)`.

`sample_training_rally(rng, noise="random") -> dict` with `features (N,F)`, `xyz (N,3)` (truth), `valid (N,)`
(frames from the first true hit on), `K, R, t_cam, img_size`. With `noise="random"`, draw pix_sigma U(0,2.5),
dropout U(0,0.35), false_pos_rate U(0,0.03), kp_sigma U(0,1.5), hit_time_jitter U(0,0.01) per rally. `noise="none"`
sets them all to 0. Camera from `sample_broadcast_camera(rng)`; image size randomly 1280×720 or 1920×1080.

`TARGET_SCALE = (6.0, 12.0, 2.0)`: the network predicts xyz divided by this.

## `tennis3d/lift.py` (torch)
- `LiftNet(features=FEATURES, d_model=128, layers=4, heads=4, max_len=1024)`: a linear input projection plus a
  sinusoidal position encoding over frame index, then a TransformerEncoder (batch_first, pre-norm, dropout 0.1), then a
  linear head to 3. It takes `x (B,N,F)` and `pad_mask (B,N)` (True = padding) and returns `(B,N,3)` in scaled units.
  About 1M parameters.
- `collate(list_of_dicts) -> dict of tensors` pads to the longest sequence, with `pad_mask`.
- `lift_loss(pred, batch) -> (loss, parts)`: L1 between `pred * TARGET_SCALE` and xyz over valid, non-pad frames, plus
  0.1 × a reprojection term (mean pixel error of the predicted points projected with the batch's true K, R, t, divided
  by 100) over valid frames with an observation that is not a false positive, plus `relu(BALL_RADIUS − z)` mean.
  `parts` is a dict with each term as a float. The loss is exactly 0 when pred equals the scaled truth on every frame.
- `RallyStream(seed, worker_count)`: an IterableDataset of `sample_training_rally` with per-worker seeds, so that a
  fixed seed gives a reproducible stream.
- `train(cfg: dict) -> path`: AdamW (lr 3e-4, weight decay 0.01), cosine schedule with 1000 warm-up steps, batch 64,
  grad-clip 1.0, bf16 autocast on CUDA. Checkpoints `{"model": state_dict, "cfg": cfg, "step": n}` to
  `cfg["out"]/last.pt` every 2000 steps and at the end. Every 2000 steps it logs the mean validation loss and the
  median 3D RMSE (m) on a fixed validation set of 200 rallies (seed 424242, noise "random"). cfg keys: `steps`,
  `batch`, `workers`, `lr`, `out`, `seed`, `device`, `d_model`, `layers`, `heads`.
- `load(path, device="cpu") -> LiftNet`; `reconstruct(uv, conf, cam_or_kp, fps, events=None, *, img_size,
  net_kp_uv, hit_times, model) -> (N,3)`: method C with the same signature as method B (cam_or_kp must be keypoints;
  a Camera is refused with ValueError because C never sees the true camera). Returns metres, NaN before the first hit.

## `scripts/train_lift.py`, `scripts/eval_lift.py`
- `python scripts/train_lift.py --steps S --batch B --workers W --out DIR [--device cuda] [--seed 0]`
- `python scripts/eval_lift.py --ckpt DIR/last.pt --n N --seed S --out DIR2`: on N rallies (seed S + i, realistic
  noise: pix_sigma=1, dropout=0.1, false_pos_rate=0.02, hit_time_jitter=0.005, kp_sigma=1), compute method C and
  method B (`physics_fit.reconstruct` with the keypoints). Writes `results.json` and `summary.md` (median/p90/max
  RMSE, median bounce error, where C's bounces are local z minima under 0.15 m, and seconds per rally). Prints
  summary.md.
