# Interface: tennis-bench3 (noise-scaled guide acceptance, final benchmark)

Builds on PR #8 (`physics_fit.fit_rally(init_xyz=)`, `hybrid`, `bench`). Read `tennis3d/physics_fit.py` first.

## `physics_fit.pixel_noise(uv, fps) -> float`
- Input: `uv` (N, 2) pixels with NaN for missing frames, and fps.
- Output: a robust estimate of the per-axis Gaussian pixel noise σ, in pixels.
- Method, suggested:
  - Over runs of consecutive finite frames, fit a quadratic in time to each sliding window of 7 frames.
  - Take the residual of the centre frame.
  - Return 1.4826 × the median absolute residual, corrected for the fit's degrees of freedom so that pure Gaussian noise
    gives σ (compute the factor for a 7-point quadratic: the centre residual variance is σ²(1 − h), with h the centre leverage).
- Robust to 2% false positives. Returns NaN if fewer than 7 consecutive finite frames exist.

## Guided acceptance in `fit_rally`
- The guided shot is accepted when `rms ≤ max(3.0, 1.5 × σ̂)`, with σ̂ = `pixel_noise` of that shot's frames.
  If σ̂ is NaN, use 3.0.
- The bounce condition and everything else are unchanged.
- Nothing changes when `init_xyz` is None.

## Benchmark
No code change in bench.py, unless a change is needed for the run below.
