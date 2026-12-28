# linkedin-slop: where things stand

**Goal:** Open-source tennis 3D ball reconstruction from one camera with three methods (zero-shot depth, physics state
estimation, learned lifting), measured on exact synthetic 3D ground truth, as the basis for a LinkedIn post
answering OpenAI's GPT-6.3 Astra tennis demo ("right tool for the job").

**State (2026-12-28): CLOSED by the owner.** Everything is on master; nothing is running and no plan is open.

- Simulated rallies (30 held-out): H 6.4 cm median, 152/153 calls; B 6.7 cm; C 12.1 cm; depth networks 6.4 m or worse.
- OpenAI's clip: 16 shots, all first bounces in, closest call IN by a few cm (Astra's published view: OUT by 9.6 cm).
- Public: repo README, https://noppawit-earth.github.io/projects/tennis3d/, and the LinkedIn draft in posts/linkedin.md.

**Known flaw, not fixed (owner's choice):** on OpenAI's clip 14 of 16 shots start in the wrong place, so speeds and net clearances
there are not reliable. It is stated in the README, the write-ups and the LinkedIn draft. Details: notes/decisions/2026-12-19-astra-clip.md.

**If reopened:** in fit_rally, tie consecutive shots together at the hit and bound each launch to the hitter's area; then rerun the clip
and re-render (scripts on the 3070 in ~/tennis3d-results/compare3d/). Also open: automatic hit detection on real clips, retraining C at
several frame rates, running the clip through the Astra API.
