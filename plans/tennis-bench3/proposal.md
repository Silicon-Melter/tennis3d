WHAT WE WILL BUILD
1. A pixel-noise estimate from the 2D track itself: `physics_fit.pixel_noise(uv, fps)`.
2. The hybrid's acceptance test for a guided shot scales with it: rms ≤ max(3 px, 1.5 × estimated noise) instead of a fixed 3 px.
   With the fixed limit, the hybrid never used C's guess at 4 px noise (0 of 123 shots) and fell back to plain B.
3. The benchmark rerun with the 120k-step C (lift-v3): the final table for the post.

HOW WE WILL TEST IT
Hidden tests:
- The noise estimate on synthetic parabolic tracks with known Gaussian noise (σ 0.5, 1, 2, 4 px) is within 25%.
- At 4 px noise, a perfect guess is now accepted (guided > 0).
- A garbage guess at 4 px still falls back (no worse than B).
- All existing tests still pass, so fit_rally without a guess is unchanged.
Then a cmd step runs the full benchmark on the 3070 (the GPU training is over, so the CPU is free).

WHY THIS TEST
- The noise estimate is the new decision input. Testing it against a known σ separates "estimates noise right" from
  "the threshold is right".
- The 4 px pair tests both sides of the threshold: it accepts a good guess and rejects a bad one.

COMPUTE
CPU only, about 30–40 min for the benchmark.
