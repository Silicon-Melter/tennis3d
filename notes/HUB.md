# linkedin-slop: where things stand

**Goal:** Open-source tennis 3D ball reconstruction from one camera with three methods (zero-shot depth, physics state
estimation, learned lifting), measured on exact synthetic 3D ground truth, as the basis for a LinkedIn post
answering OpenAI's GPT-6.3 Astra tennis demo ("right tool for the job").

**State (2026-12-17):** Simulator (PR #1) and renderer (PR #2) merged, both swe-verify PASS. Running on the 3070: `tennis-realism` (anti-aliasing so a distant ball is not invisible, higher net clearance, the missing off-axis depth test) and `tennis-physics` (method B). Owner lets the lead run this project end to end.
(notes/decisions/2026-12-17-tennis-methods.md). Test container now has numpy, scipy, OpenCV. P1 `tennis-sim` is being sent.

**Next:** P1 simulator → P1b renderer → P2 physics (B), P3 depth (A), P4 learned (C) → P5 benchmark + demo + post. GPU steps run on the 3070, GPU 1.

**Open questions for the owner:** none.
