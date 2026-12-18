# 2026-12-17 Method C (learned lifting) result

Plan tennis-lift3; training stopped at the 150-min step limit at step 18,000 of 40,000 (plan aborted; lead verified and merged the code as PR #7, swe-verify PASS @ 6f763de). Checkpoint: 3070:~/tennis3d-runs/lift-v1/step18000.pt (sha256 98a1e735...).

Validation (200 rallies, seed 424242) median RMSE: 1.30 m @2k, 0.80 @4k, 0.71 @6k, 0.53 @8k, 0.37 @14k, 0.35 @16k, 0.32 @18k; still falling.

Eval, 30 fresh rallies (seed 11000, realistic noise): C median 0.337 m, p90 0.422, max 0.486, bounce 0.207 m, 87 missed bounces, 0.04 s/rally. B median 0.066 m, p90 0.124, max 0.658, bounce 0.028 m, 2 missed, 9.1 s/rally.

Why short: 40k steps planned as 2 h without measuring throughput; data generation is CPU-bound. Training used GPU 0 although the job was booked on GPU 1 (script used "cuda"; board-job does not set CUDA_VISIBLE_DEVICES): pin it in the next run.

## Full run (plan tennis-lift-full)
The owner gave the Go for the full 40k-step run in the lead chat on 2026-12-17 ("Yes can you take my go here");
the lead recorded it on the 3070 with `board-plan ok tennis-lift-full`. GPU 1 pinned with CUDA_VISIBLE_DEVICES=1,
OMP_NUM_THREADS=1, 28 workers; time limit 8 h.

### Result (accepted 2026-12-17 23:44)
Trained 19:07–23:38 (4 h 32 min) on GPU 1, exit 0. Checkpoint 3070:~/tennis3d-runs/lift-v2/last.pt (sha256 f485c443...).
Validation median RMSE: 0.87 m @4k, 0.53 @8k, 0.38 @12k, 0.32 @20k, 0.25 @28k, 0.22 @36k, 0.214 @40k (still falling ~4% per 4k).
Eval, same 30 rallies (seed 11000): C median 0.182 m, p90 0.323, max 0.333, bounce 0.145 m, 61 missed, 0.009 s/rally.
B: median 0.067, p90 0.106, max 0.461, bounce 0.028, 2 missed, 3.7 s/rally.
C improved on all 30 rallies, but it beats B on only 1 of them.

Finding: B differed on 5 of 30 rallies between the two evals. **Corrected 2026-12-18:** this is mostly not nondeterminism.
The tennis-lift3 eval ran in a worktree made before PR #5 (tennis-physics-robust) was merged, so it scored the
**old** B. On the Pi, the old code (6f763de) reproduces the old 3070 numbers exactly (11029 0.6581, 11011 0.1239), and the current code reproduces the new ones
(11029 0.116, 11011 0.0957, 11017 0.1187, 11022 0.0712). So 4 of the 5 changes are the #5 fix, and rally 11029 is the
discriminating regression rally #5 lacked (old 0.658 m -> new 0.116 m).
The remaining real effect: rally 11002 with the current code gives 0.461 m on the 3070 (x86) and 0.2885 m on the Pi (ARM).
That is a platform floating-point difference on one hard rally. B is stable on the Pi under pixel perturbations of 1e-9 to 1e-3 px,
and BLAS thread count (1 vs 4) changes nothing.
Lesson: an eval that compares against a method must run on master, not on a plan branch cut before that method's latest merge.
