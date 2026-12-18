# tennis-bench2: hybrid C→B, benchmark across noise settings, regression tests

## WHAT YOU ASKED FOR
- Option 2 from 2026-12-18: use the trained network (C) as the starting point for the physics fit (B), and build one benchmark table
  of B, C and the hybrid (H) across noise settings.
- Pinned regression tests for B (rally 11029) and for C's metre scaling.

## WHAT WAS BUILT
- `physics_fit.fit_rally(..., init_xyz=)`: a ballistic start from C's points for each shot. If it fits the image (rms ≤ 3 px, and the bounce
  is kept), the shot is accepted; otherwise it falls back to B's full search. `FIT_STATS` counts guided and fallback shots.
- `tennis3d/hybrid.py`: C, then B guided by C.
- `metrics.call_accuracy`: in/out calls, overall and within 25 cm of a line.
- `python -m tennis3d.bench`: the table.

## HOW IT WAS TESTED, AND WHY THAT WAY
- 22 hidden tests by a separate writer: perfect guess within 1 cm, using fewer optimiser calls (a speed test that does not depend
  on the machine), garbage guess no worse than B, B unchanged without a guess, hand-placed in/out cases, rally 11029, and the bench
  end to end.
- The lead's swe-verify (PASS @ b094e83): full suite 243 passed on the Pi. Five mutations, each caught by a test: guide never
  used, fallback disabled, close-call threshold, C without metre scaling, and the pre-#5 B on rally 11029.

## TEST DESIGN
The earlier tennis-bench was aborted because its hidden test counted the summaries' call totals as rallies. This plan fixed
the results.json layout in the interface.

## RESULT
30 unseen rallies (seed 11000), 40k-step C. Median / max 3D RMSE in m, call accuracy, seconds per rally on a 3070 shared
with training:

| Condition | B | C | H (C→B) | H guided shots |
|---|---|---|---|---|
| realistic (1 px, 10% drop) | 0.067 / 0.461, 151/153, 7.5 s | 0.182 / 0.333, 92/153 | **0.064 / 0.126, 152/153, 3.9 s** | 121/123 |
| pixel noise 0 | 0.033 / 0.081, 152/153 | 0.196 / 0.311 | 0.033 / 0.115, 152/153 | 120/123 |
| pixel noise 2 px | 0.116 / **1.52**, 148/153 | 0.195 / 0.338 | **0.112 / 0.307**, 150/153 | 111/123 |
| pixel noise 4 px | 0.281 / 2.69, 145/153 | **0.227 / 0.359**, 88/153 | = B (0 guided) | 0/123 |
| dropout 0 | 0.058 / 0.170 | 0.210 / 0.305 | 0.057 / 0.168, 3.8 s vs 7.6 s | 122/123 |
| dropout 30% | 0.069 / 0.671 | 0.251 / 0.351 | **0.068 / 0.151** | 122/123 |

- H keeps B's accuracy and is about 2× faster, and it removes B's bad tail: worst rally 0.13 m against 0.46 m at realistic noise,
  0.31 m against 1.52 m at 2 px.
- Close calls (within 25 cm of a line): B and H 7/7 except at 4 px (5/7); C 0/7 in every condition, because it misses about 40% of bounces.
- At 4 px, C has a lower median than B (0.227 against 0.281 m). The learned model degrades more gracefully under heavy noise.
- **Spec flaw (the lead's):** the fixed 3 px acceptance threshold rejects every guided shot at 4 px noise, so H falls back to B
  there. The threshold should scale with the measured track noise. Follow-up.

## WHAT THIS DOES NOT PROVE
- Synthetic rallies only.
- Seconds were measured while the 120k training ran on the same machine, so they are noisy. The 2× gain is backed by the
  optimiser-call test, not by timing.
- C is the 40k checkpoint. The 120k checkpoint lands tonight, and the bench will be rerun with it.

## WHAT YOU NEED TO DO
Nothing. The lead merges and reruns with the 120k checkpoint.
