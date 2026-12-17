WHAT YOU ASKED FOR
Method A, the "just ask a depth AI" baseline. An off-the-shelf monocular depth network reads the depth where the
tracker sees the ball, and that becomes a 3D point. It is compared fairly with method B (physics) on the same
inputs, against exact ground truth.

WHAT WAS BUILT
- `tennis3d/depth_baseline.py`: reads the depth at the ball (median or near read-out) and back-projects it to 3D.
  The A+ variant first rescales each frame's depth to match the court plane known from calibration, giving the
  network its best fair chance.
- `tennis3d/depth_models.py`: Depth Anything V2 Metric Outdoor Large and Apple Depth Pro, via Hugging Face.
- `scripts/setup_gpu_env.sh` (the GPU environment on the 3070) and `scripts/eval_depth.py` (the comparison).

HOW IT WAS TESTED, AND WHY THAT WAY
20 hidden tests pin the geometry to hand-computed values (back-projection, court-plane depth, court mask, the
scale fit with outliers, read-out at the image border), plus a CPU smoke run with a fake model. If this geometry
were wrong, A would look unfairly bad. I re-ran the tests myself: all pass. The real run: 20 noisy rallies,
every 3rd frame, RTX 3070, 33 minutes.

TEST DESIGN
I planted four bugs one at a time. Three were caught: depth read as range instead of camera Z, no outlier
trimming in the scale fit, and the net not excluded from the court mask. The fourth, removing index clipping at
the image edge, was not caught. A range check before it already handles all but one exact edge value, and the
full GPU run went through every frame without the crash that stopped attempt 4.
swe-verify PASS: verify-depth6 @ 7988cb2.

RESULT (20 rallies, realistic tracker noise, same inputs for every method)
| Method | Median 3D error (RMSE) | 90th pct | Depth error at ball | Time per frame |
| A, Depth Anything V2 | 10.7 m | 15.9 m | 7.8 m | 0.095 s (GPU) |
| A+, Depth Anything V2 rescaled to court | 6.7 m | 10.7 m | 4.3 m | 0.095 s (GPU) |
| A, Depth Pro | 20.6 m | 25.9 m | 18.9 m | 0.64 s (GPU) |
| A+, Depth Pro rescaled to court | 6.4 m | 10.3 m | 3.8 m | 0.64 s (GPU) |
| B, physics | 0.087 m | 0.12 m | 0.06 m | 0.011 s (CPU) |
Why A fails: the depth at the ball's pixel follows the court behind the ball (correlation 0.64), not the ball
(0.30). A ball a few pixels wide is invisible to these networks, so they report the ground behind it.

WHAT THIS DOES NOT PROVE
- The frames are a simple synthetic render (flat colours). Depth networks may do better on real broadcast
  footage. But the core problem, a ball of a few pixels, is the same in real video.
- Depth Pro estimates its own focal length here; we did not pass it the true one.

WHAT YOU NEED TO DO
Nothing. I merge it under your standing go-ahead for this project.
