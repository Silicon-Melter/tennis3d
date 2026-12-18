# 2026-12-18 Train method C longer, and add a C→B hybrid

Context: the 40k run reached test median 0.182 m against B's 0.067 m. Validation was still falling.
A power-law fit to the validation curve gives 0.115–0.133 m at 120k steps.

Decision (owner, in the lead chat: "As you recommend"):
1. **tennis-lift-long**: train 120k steps on 3070 GPU 1, about 14 h, the cosine schedule stretched over the whole run.
   This answers "undertrained". The owner's Go was recorded on the 3070 with `board-plan ok tennis-lift-long`.
2. **Hybrid C→B in tennis-bench**: use C's output as the initial guess for B's shooting fit, to get B's accuracy at
   less cost. It may also fix B's run-to-run differences.
3. Deferred: change C to predict an initial state per shot and integrate it with physics (bounce kinks by construction).

Why not only more training: C misses 61 bounces (B misses 2). A regressor that outputs one position per frame
smooths the bounce kink, and more steps reduce that but do not remove it.

Correction (same day): "B is not reproducible" in the tennis-lift-full report was wrong. The earlier eval used pre-#5 B
(see 2026-12-17-method-c-result.md). tennis-bench therefore drops "make B deterministic" and instead adds:
- a pinned regression test on rally 11029 (old B 0.658 m, current B 0.116 m);
- a note that rally 11002 differs between x86 and ARM.

## Result of tennis-lift-long (accepted 2026-12-19 03:30)
120k steps, 13:06–03:21 (14 h 15 min), exit 0. Checkpoint 3070:~/tennis3d-runs/lift-v3/last.pt (sha256 11eca4b0...).
Validation median 0.133 m (forecast 0.115–0.133). Test (seed 11000): C median 0.121 m, p90 0.207, max 0.259,
bounce 0.115 m, 33 missed bounces (40k: 0.182 m, 61 missed). B is identical with BLAS pinned to one thread.
3× compute gave 33% less error; C is still 1.8× worse than B.
