WHAT YOU ASKED FOR
A tennis simulator that gives exact 3D ground truth, so every method in the LinkedIn post (depth model, physics,
learned) can be scored in centimetres instead of "looks right". This is step 1 of 5.

WHAT WAS BUILT
Package `tennis3d/` (758 lines):
- Ball flight with gravity, air drag and spin (Magnus), RK4. The flight stops at the exact moment of ground contact.
- Bounce: vertical speed × 0.75; friction either slows the skid or brings the ball to rolling.
- Rallies of 2–6 shots between two players. Every shot clears the net; about 10% of final shots land out.
- A broadcast camera behind the near baseline, with random height, distance and zoom.
- What a tracker would see: pixel noise, missed frames, false detections, hit times with jitter (in place of audio).
- One .npz file per rally, a `python -m tennis3d.dataset` command, and the scoring functions: 3D error, bounce error,
  in/out calls, net clearance.

HOW IT WAS TESTED, AND WHY THAT WAY
96 hidden tests, written by a different worker (Sonnet) from the spec, before the code (Codex) existed. They compare
against answers worked out independently: the no-air parabola and its landing time, bounce impulses computed by hand,
energy that never increases, hand-computed camera projections, line calls on hand-placed bounces. I re-ran them
myself on the Pi in the project's test container: 96 passed.

TEST DESIGN
- Spin sign wrong (topspin lifting the ball): I planted that bug and a test failed.
- Camera mirrored left/right: I planted it and a test failed.
- Line calls ignoring the ball's radius: I planted it and a test failed.
- Bounce gaining energy: 500 random bounces are checked.
- Rallies with impossible shots: 100 rallies are checked for net clearance and in/out labels; 400 for the out rate.
swe-verify PASS: verify-sim @ 3f61854.

RESULT
Over 200 simulated rallies: median ball speed just after a hit 28.7 m/s (103 km/h; 95th percentile 45 m/s),
median net clearance 0.42 m, out rate 9%, 3.9 shots per rally, 0.15 s to generate a rally on the Pi.

WHAT THIS DOES NOT PROVE
- That the rallies look like pro tennis in every respect. Return shots are struck where the ball crosses the
  hitter's line, so contact height is low (median 0.45 m; real groundstrokes are nearer 1 m). Serves and doubles
  are not simulated. I will tighten contact height in the renderer plan.
- No video yet: methods A (depth model) and C need rendered frames (next plan, tennis-render).
- The physics constants (drag 0.55, restitution 0.75) are textbook values, not fitted to real footage.

WHAT YOU NEED TO DO
Read this and merge the pull request. Nothing else is needed; I will send the renderer plan next.
