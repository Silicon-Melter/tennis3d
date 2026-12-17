WHAT YOU ASKED FOR
Synthetic video realistic enough to judge a depth model and a ball tracker fairly: a distant ball must not vanish,
thin lines must not break up, and rallies should look like real groundstrokes.

WHAT WAS BUILT
- Anti-aliasing in `tennis3d/render.py`. Each pixel's colour is now the average over its area: 3×3 samples for the
  court and net, 5×5 per exposure sample for the ball. Depth is still exact at the pixel centre, and a visible ball
  always gets at least one depth pixel.
- Higher shots in `tennis3d/rally.py`: each shot clears the net by 0.5–1.8 m (before: 0.35–0.95). The coder solves all
  three launch velocities so each shot hits exactly the clearance drawn for it, instead of only aiming for it.
  That is a stricter reading of my spec, and I accepted it.

HOW IT WAS TESTED, AND WHY THAT WAY
18 new hidden tests from a separate worker:
- A tiny ball leaves its true area in colour wherever it sits within a pixel, and whether it is still or moving fast.
- A sideline 0.4–0.8 px wide shows its true width with no gaps.
- Depth at the image corners is the distance along the camera axis.
- New net clearances and contact heights.
I re-ran all 150 tests myself in the project's container: all pass.

TEST DESIGN
I planted four bugs one at a time, and each one was caught:
- depth measured along the ray (the bug the last plan's tests missed);
- point-sampled background;
- point-sampled ball;
- the old flat shots.
swe-verify PASS: verify-realism @ 2500561.

RESULT
A ball 37 m away is visible as a faint 1×3 px streak, as in real 720p video. Distant lines are continuous. Returns
are struck at a median 0.85 m (p5 0.63, p95 1.16), up from 0.62.

WHAT THIS DOES NOT PROVE
- Frames are still flat cartoon colours: no lighting, shadows, crowd or camera noise. A depth model may behave
  differently on real broadcast footage, so the post will also show method A on real frames.
- A ball in front of the white far player is low-contrast. Real footage has the same problem.

WHAT YOU NEED TO DO
Nothing; the lead merges it (owner's standing OK).
