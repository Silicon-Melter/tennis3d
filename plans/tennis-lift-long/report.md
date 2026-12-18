# tennis-lift-long: method C trained for 120,000 steps

## WHAT YOU ASKED FOR
Option 1 from 2026-12-18: train C three times longer (120k steps) on 3070 GPU 1, so the post can't be dismissed with "the
network was undertrained", and score it on the same 30 rallies.

## WHAT WAS BUILT
No code. Checkpoint 3070:~/tennis3d-runs/lift-v3/last.pt (sha256 11eca4b0…19b2). Trained 13:06–03:21, 14 h 15 min, exit 0.

## HOW IT WAS TESTED, AND WHY THAT WAY
The code was verified in PR #7. The lead read the validation curve and the evaluation, and compared both with the 40k run on the same seeds.

## TEST DESIGN
- Same 30 held-out rallies (seed 11000) and realistic noise as the 40k evaluation.
- Validation on 200 fixed rallies every 2,000 steps.

## RESULT
| Metric | B | C 40k | C 120k |
|---|---:|---:|---:|
| Median 3D RMSE | 0.067 m | 0.182 m | **0.121 m** |
| P90 | 0.106 m | 0.323 m | 0.207 m |
| Max | 0.461 m | 0.333 m | 0.259 m |
| Median bounce error | 0.028 m | 0.145 m | 0.115 m |
| Missed bounces | 2 | 61 | 33 |
| Seconds per rally | 3.8 | 0.009 | 0.023 |

- Validation median: 0.46 m @10k, 0.31 @20k, 0.25 @40k, 0.19 @60k, 0.15 @80k, 0.14 @100k, 0.133 @120k.
  - The lead's power-law forecast for validation was 0.115–0.133 m; it landed at the top of that range.
  - The test-set forecast was about 0.10–0.11 m; it landed at 0.121 m.
- Three times the compute gave C 33% less error and halved its missed bounces. It is still 1.8× worse than B.
- B is identical to the earlier run (0.0674 / 0.1055 / 0.4610) with BLAS pinned to one thread. This confirms thread count does not change B on x86.

## WHAT THIS DOES NOT PROVE
- Synthetic data only.
- The curve is still falling slowly (−3.6% over the last 10k steps).
- C's timing per rally varied with load on the machine.

## WHAT YOU NEED TO DO
Nothing. Next is tennis-bench3: a noise-scaled acceptance threshold for the hybrid, and the benchmark rerun with this checkpoint.
