WHAT YOU ASKED FOR
A fix for method B's one failure mode: the rally's first shot was sometimes fitted with no bounce at the wrong depth,
off by metres, and the error spread to the next shot.

WHAT WAS BUILT
Changes to `tennis3d/physics_fit.py` only:
- Every shot except the last is assumed to touch the ground before the next hit. The fit searches many contact
  times across the shot and keeps a bounced solution unless it fits the pixels more than 2x worse. Volleys can
  switch this off with `assume_bounce=False`.
- A shot passes its end position to the next shot only if it bounced and fits within 3 px.
- If two neighbouring shots disagree by more than 0.5 m at the hit, the worse-fitting one is refitted to meet the
  other.

HOW IT WAS TESTED, AND WHY THAT WAY
6 hidden tests from a separate worker, aimed at the worst rallies, not the median. I re-ran all 180 tests myself:
all pass. Then I ran the old and the new code on the same 100 fresh rallies the tests never used.

TEST DESIGN
A weakness I found: with the fix turned off, the 3 worst-case hidden tests still pass. Their rallies happen not to
hit the failure. So the real proof is my own side-by-side on fresh rallies. On heavy noise, the old code's worst
rally is off by 2.14 m. The new code's worst is 0.37 m. The next plan that touches the physics fit will add one
such rally as a fixed test.
swe-verify PASS: verify-robust @ c47172c.

RESULT (same fresh rallies, old -> new)
| Condition | Median 3D error | 90th pct | Worst rally | In/out right |
| Perfect input (n=10) | 0.0 -> 0.0 cm | 0.0 -> 0.0 cm | 0.00 -> 0.00 m | 100% |
| Realistic noise (n=40) | 6.3 -> 5.9 cm | 12.6 -> 12.4 cm | 0.20 -> 0.20 m | 100% |
| Heavy noise (n=30) | 14.0 -> 11.4 cm | 24.7 -> 17.5 cm | 2.14 -> 0.37 m | 100% |
| Calibrated camera (n=20) | 8.1 -> 7.6 cm | 12.2 -> 11.1 cm | 0.14 -> 0.14 m | 100% |
8-9 s per rally on the Raspberry Pi (limit 15 s).

WHAT THIS DOES NOT PROVE
- A shot with no bounce before the next hit (a volley) is only handled if the caller says so. The default assumes
  every shot bounces.
- A long gap in detections still leaves the bounce time and depth uncertain (the coder's own warning).
- Synthetic data only, with the simulator's own physics.

WHAT YOU NEED TO DO
Nothing. I merge it under your standing go-ahead for this project.
