WHAT WE WILL BUILD
Nothing new. Train method C (merged in PR #7) for 120,000 steps, three times the 40,000-step run (tennis-lift-full:
test median 0.182 m, validation 0.214 m and still falling). The cosine learning-rate schedule stretches over the whole
run. Then score it against physics (method B) on the same 30 unseen rallies (seed 11000).

HOW WE WILL TEST IT
The code is already verified (swe-verify PASS @ 6f763de). The checks are:
- the training log: validation error every 2,000 steps on 200 fixed rallies;
- the final evaluation table, compared with 40k (C 0.182 m, B 0.067 m).
A power-law fit to the 40k validation curve predicts 0.115-0.133 m validation error at 120k. That is the expectation to test.

WHY THIS TEST
It answers "the network was undertrained" before anyone raises it in the post. The same seed allows a direct comparison.
The evaluation pins BLAS threads to 1, to see whether B's run-to-run differences on 5 rallies come from thread
count (a clue for the tennis-bench fix).

COMPUTE
- Training: GPU 1 on the 3070, pinned with CUDA_VISIBLE_DEVICES=1, same settings as tennis-lift-full (2.45 steps/s,
  limited by CPU data generation). Expected 13.6 h; time limit 16.5 h.
- Evaluation: CPU, about 10 minutes.
- The owner approved the run in the lead chat on 2026-12-18 ("As you recommend", after the lead proposed a
  120k-step, about 14 h run on 3070 GPU 1).
