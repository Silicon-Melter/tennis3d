# 2026-12-17 Method C (learned lifting) result

Plan tennis-lift3; training stopped at the 150-min step limit at step 18,000 of 40,000 (plan aborted; lead verified and merged the code as PR #7, swe-verify PASS @ 6f763de). Checkpoint: 3070:~/tennis3d-runs/lift-v1/step18000.pt (sha256 98a1e735...).

Validation (200 rallies, seed 424242) median RMSE: 1.30 m @2k, 0.80 @4k, 0.71 @6k, 0.53 @8k, 0.37 @14k, 0.35 @16k, 0.32 @18k; still falling.

Eval, 30 fresh rallies (seed 11000, realistic noise): C median 0.337 m, p90 0.422, max 0.486, bounce 0.207 m, 87 missed bounces, 0.04 s/rally. B median 0.066 m, p90 0.124, max 0.658, bounce 0.028 m, 2 missed, 9.1 s/rally.

Why short: 40k steps planned as 2 h without measuring throughput; data generation is CPU-bound. Training used GPU 0 although the job was booked on GPU 1 (script used "cuda"; board-job does not set CUDA_VISIBLE_DEVICES): pin it in the next run.

## Full run (plan tennis-lift-full)
The owner gave the Go for the full 40k-step run in the lead chat on 2026-12-17 ("Yes can you take my go here");
the lead recorded it on the 3070 with `board-plan ok tennis-lift-full`. GPU 1 pinned with CUDA_VISIBLE_DEVICES=1,
OMP_NUM_THREADS=1, 28 workers; time limit 8 h.
