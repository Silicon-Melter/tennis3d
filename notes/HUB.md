# linkedin-slop: where things stand

**Goal:** Open-source tennis 3D ball reconstruction from one camera with three methods (zero-shot depth, physics state
estimation, learned lifting), measured on exact synthetic 3D ground truth, as the basis for a LinkedIn post
answering OpenAI's GPT-6.3 Astra tennis demo ("right tool for the job").

**State (2026-12-17):** Merged: simulator (#1), renderer (#2), realism (#3), method B physics fit (#4), all swe-verify PASS. Method B on fresh rallies: median 3D error 10 cm (realistic noise), 99% in/out right; the first-shot no-bounce failure is fixed (#5, heavy-noise worst rally 2.14 m -> 0.37 m on fresh seeds; its hidden tests do not separate old from new code, so the next physics plan pins a failing rally as a test). Method A merged (#6): best depth network rescaled to the court is 6.4 m median 3D error vs B 0.087 m on the same 20 rallies; the depth at the ball follows the court behind it (corr 0.64), not the ball (0.30); see notes/decisions/2026-12-17-method-a-result.md. Method C merged (#7): 18k-of-40k-step checkpoint, median 0.337 m vs B 0.066 m on 30 fresh rallies, 230x faster but misses most bounces; training was cut at the 150-min limit (CPU-bound data, 1.5-2.4 steps/s) and ran on GPU 0 although booked on GPU 1.
(notes/decisions/2026-12-17-tennis-methods.md). Test container now has numpy, scipy, OpenCV. P1 `tennis-sim` is being sent.

**Next:** P1 simulator → P1b renderer → P2 physics (B), P3 depth (A), P4 learned (C) → P5 benchmark + demo + post. GPU steps run on the 3070, GPU 1.

**Open questions for the owner:** none. tennis-lift-long (120k steps, approved 2026-12-18) training on 3070 GPU 1; tennis-bench2 (hybrid C→B, benchmark, regression tests) on 3070; tennis-bench aborted: its hidden test counted summary call dicts and failed correct code (17/18 passed).
