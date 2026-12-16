# linkedin-slop: where things stand

**Goal:** Open-source tennis 3D ball reconstruction from one camera with three methods (zero-shot depth, physics state
estimation, learned lifting), measured on exact synthetic 3D ground truth, as the basis for a LinkedIn post
answering OpenAI's GPT-6.3 Astra tennis demo ("right tool for the job").

**State (2026-12-17):** Simulator merged (PR #1, swe-verify PASS). Renderer plan resent as `tennis-render2` on the 3070 (first attempt aborted: its hidden tests checked points outside their own camera view). Owner lets the lead run this project end to end (accept, merge, send) without code approval.
(notes/decisions/2026-12-17-tennis-methods.md). Test container now has numpy, scipy, OpenCV. P1 `tennis-sim` is being sent.

**Next:** P1 simulator → P1b renderer → P2 physics (B), P3 depth (A), P4 learned (C) → P5 benchmark + demo + post. GPU steps run on the 3070, GPU 1.

**Open questions for the owner:** none. Blocked until 03:00 (Asia/Bangkok): the Claude worker account on the 3070 hit its 5-hour limit; then run `board-plan decide tennis-render2 tests redo "retry after usage reset" --machine 3070` on branch plan/tennis-render2/spec.
