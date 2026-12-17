# tennis-lift-full: method C trained for the full 40,000 steps

## WHAT YOU ASKED FOR
Train the method C model (learned 2D→3D lifting) for the full 40,000 steps on GPU 1 of the 3070, then score it on the same
30 unseen rallies (seed 11000) as the half-trained model, next to method B (physics). The owner gave the Go in chat on 2026-12-17.

## WHAT WAS BUILT
No code. The run made a checkpoint, `~/tennis3d-runs/lift-v2/last.pt` on the 3070 (sha256 f485c443…d5dd, 3.2 MB).
The lead keeps a copy in its scratchpad.
- Training: 19:07–23:38, 4 h 32 min, about 2.45 steps/s, on physical GPU 1 (pinned with CUDA_VISIBLE_DEVICES=1), exit 0.
- Evaluation: `~/tennis3d-results/lift-eval-v2/{summary.md,results.json}`.

## HOW IT WAS TESTED, AND WHY THAT WAY
The code was verified and merged in PR #7 (swe-verify PASS @6f763de). This plan only runs that code.
The lead read the training log's validation curve and the evaluation output, and compared each rally with the step-18k evaluation on the same seeds.

## TEST DESIGN
- Same 30 held-out rallies with realistic noise as the step-18k run.
- C is compared with B on every rally.
- Validation on held-out camera setups every 2,000 steps.

## RESULT
| Metric | B physics | C @18k (earlier) | C @40k (this run) |
|---|---:|---:|---:|
| Median 3D RMSE | 0.067 m | 0.337 m | **0.182 m** |
| P90 3D RMSE | 0.106 m | 0.422 m | 0.323 m |
| Max 3D RMSE | 0.461 m | 0.486 m | 0.333 m |
| Median bounce error | 0.028 m | 0.207 m | 0.145 m |
| Missed bounces | 2 | 87 | 61 |
| Seconds per rally | 3.7 | 0.04 | 0.009 |

Validation median RMSE: 0.87 m @4k, 0.53 @8k, 0.38 @12k, 0.32 @20k, 0.25 @28k, 0.22 @36k, 0.214 @40k.
The curve is still falling slowly (−4% over the last 4k steps), so the model is not converged.

- C improved on all 30 rallies.
- C beats B on only 1 rally of 30 (11002: C 0.33 m against B 0.46 m).
- C is about 400× faster than B but about 2.7× less accurate.
- C still misses about half the bounces: it smooths the sharp kink where the ball hits the ground.

**Finding: B is not reproducible.** Same seeds and same code, but B's RMSE changed on 5 of 30 rallies between the two evaluations, all of them hard ones:
- 11029: 0.658 → 0.116
- 11002: 0.288 → 0.461
- 11011: 0.124 → 0.096
- 11017: 0.128 → 0.119
- 11022: 0.067 → 0.071

The other 25 match to 1 mm. B's median barely moves (0.066 → 0.067), but its max and p90 depend on the run. The likely cause is the multi-start least-squares fit picking different minima when thread counts or BLAS order differ (this run set OMP_NUM_THREADS only for training).

## WHAT THIS DOES NOT PROVE
- Synthetic, flat-shaded rallies only. Nothing here is on real video.
- C was trained on the same simulator that made the test rallies. Real footage would be a domain shift, which would hurt C and not B's physics.
- B's tail numbers (max, p90) are not reproducible until the fit is made deterministic.
- More training would probably lower C further. It has not converged.

## WHAT YOU NEED TO DO
Nothing. The next plan (tennis-bench) will:
- make B deterministic, with a test that runs the same rally twice;
- pin a regression rally (seed 11029);
- build the A/A+/B/C comparison table with noise sweeps.
