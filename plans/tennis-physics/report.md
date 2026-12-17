WHAT YOU ASKED FOR
Method B, the classical answer to the Astra tennis demo: calibrate the camera from the court lines, then recover
the ball's 3D path from one camera using physics (gravity, drag, spin, bounces on the ground) and the hit times
from audio.

WHAT WAS BUILT
- `tennis3d/calib.py`: camera from the 14 court corners (plus the net top if given). A homography, the focal length
  from it, then a least-squares refinement.
- `tennis3d/physics_fit.py`: for each shot between two hits, find the hit time, launch position, velocity and spin
  whose simulated flight (the simulator's own physics, bounces included) best matches the 2D track. It uses several
  starting guesses, a robust loss, and drops outliers above 8 px. `reconstruct(...)` is the common entry point;
  `fitted_bounces` and `fitted_calls` give the bounce spots and the in/out calls.

HOW IT WAS TESTED, AND WHY THAT WAY
14 hidden tests from a separate worker check against the simulator's truth: exact recovery from perfect input,
realistic and heavy tracker noise, a camera calibrated from noisy keypoints, and the output contract. I re-ran all
120 tests myself: all pass. Because the code has many tuned thresholds, I also measured it on 80 fresh rallies the
tests never used.

TEST DESIGN
I planted three bugs one at a time, and each one was caught:
- the fit ignoring spin;
- no outlier rejection;
- the calibration's image centre off by 20 px.
swe-verify PASS: verify-physics @ 7f7d86a.

RESULT (fresh rallies, my own run)
| Condition | Median 3D error | 90th pct | Bounce error | In/out right |
| Perfect input | 0.0 cm | 0.4 cm | 0.0 cm | 100% |
| Realistic noise (1 px, 10% missed, 2% false, 5 ms audio) | 10 cm | 17 cm | 4 cm | 99% |
| Heavy (2 px, 30% missed) | 23 cm | 4.3 m | 7 cm | 95% |
| Camera calibrated from noisy court keypoints | 12.6 cm | 20 cm | 4 cm | 100% |
3–7 s per rally on the Raspberry Pi.

WHAT THIS DOES NOT PROVE
- A failure mode: the rally's first shot is sometimes fitted with no bounce, at the wrong depth, off by metres.
  That happened in 1 of 30 realistic rallies and 4 of 20 heavy ones. The next shot inherits the error through the
  link between shots. The follow-up plan tennis-physics-robust targets exactly this.
- Synthetic data only. The physics model in the fit is the simulator's own, so real balls (different drag, wind,
  court speed) will fit less well.
- Hit times come from a simulated audio detector with 5 ms jitter, not real audio.

WHAT YOU NEED TO DO
Nothing; the lead merges it (owner's standing OK).
