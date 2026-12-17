# linkedin-slop: where things stand

**Goal:** Open-source tennis 3D ball reconstruction from one camera with three methods (zero-shot depth, physics state
estimation, learned lifting), measured on exact synthetic 3D ground truth, as the basis for a LinkedIn post
answering OpenAI's GPT-6.3 Astra tennis demo ("right tool for the job").

**State (2026-12-17):** Merged: simulator (#1), renderer (#2), realism (#3), method B physics fit (#4), all swe-verify PASS. Method B on fresh rallies: median 3D error 10 cm (realistic noise), 99% in/out right; the first-shot no-bounce failure is fixed (#5, heavy-noise worst rally 2.14 m -> 0.37 m on fresh seeds; its hidden tests do not separate old from new code, so the next physics plan pins a failing rally as a test). Running on the 3070: `tennis-depth6` (method A, GPU eval; sixth send: 5 had a hidden test whose point lay outside its own camera; 4 crashed in the GPU run at an image-border pixel (preview on 2 rallies: A 5-25 m RMSE, A+ 6-12 m, B 0.10 m); 1 hit the default 30-min step limit, 2 had a broken hidden test (`python -I`), 3 lost its Codex coder to a tool crash and then the Codex usage limit (until 08:12 on 12-18), so 4 uses a Claude Sonnet coder). `tennis-lift3` (method C) waits for the owner's Go on the board (2 h GPU training).
(notes/decisions/2026-12-17-tennis-methods.md). Test container now has numpy, scipy, OpenCV. P1 `tennis-sim` is being sent.

**Next:** P1 simulator → P1b renderer → P2 physics (B), P3 depth (A), P4 learned (C) → P5 benchmark + demo + post. GPU steps run on the 3070, GPU 1.

**Open questions for the owner:** press Go on the board for plan tennis-lift3 (2 h of 3070 GPU 1). Leave tennis-lift2 alone: it is superseded (its overfit test bound, 0.25 m, was too tight; tennis-lift failed on it at 0.28 m after a 97% drop) and cannot be withdrawn from the lead side while it waits for an OK.
