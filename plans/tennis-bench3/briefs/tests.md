Write tests for interface.md in tests/test_pixel_noise.py and tests/test_guided_threshold.py. Read tennis3d/physics_fit.py,
tests/test_hybrid.py and the standard rally recipe in tennis3d/bench.py first. CPU only. Expected values come from your own
construction, never from running the code under test.

tests/test_pixel_noise.py
- A synthetic track: 120 frames at 50 fps, u and v each a quadratic in time spanning a few hundred pixels.
  - Add Gaussian noise σ in {0.5, 1, 2, 4} with a fixed seed.
  - `pixel_noise` is within 25% of σ for each.
- Noise-free: below 0.05 px.
- With 2% of frames replaced by points 100 px away (false positives) at σ = 1: still within 30%.
- With 20% of frames NaN at σ = 2: within 25%.
- Fewer than 7 consecutive finite frames: NaN.

tests/test_guided_threshold.py
Use the bench's standard recipe with REALISTIC noise except pix_sigma = 4, two seeds of your choice, and the true Camera.
- `init_xyz` = the true xyz: `FIT_STATS["guided"] > 0`.
  With a fixed 3 px threshold this would be 0, because the rms is about 4 px or more. Explain this in a comment.
- `init_xyz` = truth + 50 m: RMSE no worse than 1.2 × the RMSE of `init_xyz=None`, plus 2 cm.
- `init_xyz=None` gives the same output twice (determinism).
- Keep the file under 4 minutes.
