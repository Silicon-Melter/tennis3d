WHAT WE WILL BUILD
1. Hybrid C→B: the trained network's guess for each shot is the only starting point for the physics fit, instead of
   B's search over many starts. If the refined shot fits the image badly, that shot falls back to B's full search.
   The goal is B's accuracy at a fraction of its 3.7 s per rally.
2. `python -m tennis3d.bench`: B, C and the hybrid on the same unseen rallies, under pixel noise 0/1/2/4 px and
   dropout 0/10/30%. Columns: 3D error, bounce error, missed bounces, in/out calls (all and within 25 cm of a line), seconds.
3. A pinned regression test for B on rally 11029 (the B before PR #5 gave 0.658 m; the current code gives 0.116 m).
4. A unit test for the metre scaling in C's reconstruct.

HOW WE WILL TEST IT
Hidden tests cover:
- the hybrid with a perfect guess (within 1 cm), using fewer optimiser calls than B;
- the fallback on a garbage guess (no worse than B);
- B unchanged without a guess;
- in/out and close-call metrics on hand-placed bounces;
- the bench script end to end on 2 rallies.
A cmd step then runs the real benchmark on the 3070 CPU with the 40k checkpoint (4 processes, beside the 120k training).

WHY THIS TEST
- Counting optimiser calls proves "faster" in a way that does not depend on the machine.
- The garbage guess proves the hybrid is never worse than B.
- Rally 11029 tells the old B from the new one (lead-checked on the Pi).

COMPUTE
CPU only. About 30–45 min for 6 conditions × 30 rallies.
Method A is not rerun: its tennis-depth6 GPU result is reported beside the table.
