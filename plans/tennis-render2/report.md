WHAT YOU ASKED FOR
Synthetic broadcast video of the simulated rallies, with an exact depth map for every frame, so the depth-model
method (A) and the learned method (C) can be tested against truth. Also: return shots struck at a realistic height.

WHAT WAS BUILT
- `tennis3d/render.py`: a court with its lines, the net and tape, posts, sky, two box players, and a motion-blurred ball.
  Every pixel also gets a depth (its distance along the camera's viewing axis, in metres). `render_rally` writes
  video.mp4 plus depth.npz; `python -m tennis3d.render --rally f.npz --out dir` renders a saved rally.
- `tennis3d/rally.py`: a return is now struck as the ball falls after its bounce, at 0.6–1.3 m, or at the top of
  the bounce if it never gets that high. Before, it was struck at a random distance past the bounce, median 0.45 m.

HOW IT WAS TESTED, AND WHY THAT WAY
26 new hidden tests from a separate worker: lines exactly where the camera projects them, ground and net depth equal
to the camera-axis distance worked out in the test, ball disc colour, size and depth, motion blur along the direction
of travel, the net hiding the ball, sky with no depth, video and depth files with one frame per sample, and the new
contact heights. The first attempt (tennis-render) was aborted because its tests checked points their own camera
could not see. I re-ran everything myself: 132 passed (the 96 simulator tests still pass).

TEST DESIGN
- Line drawn in the wrong place: planted (baseline moved 30 cm), caught.
- Motion blur missing: planted, caught.
- Contact height back to the old code: planted, caught.
- Depth measured along the ray instead of the camera axis: planted, and **not** caught. The tests only look near the
  image centre, where the two are almost equal. I checked it myself instead: at 30 off-centre pixels, where the two
  differ by 34%, the depth matches the camera axis to 4e-8. A hidden test for this goes into the next renderer plan.
swe-verify PASS: verify-render @ a8e7e34.

RESULT
A 1280×720 rally of 356 frames rendered in 11 s on the Pi (30 ms a frame, file writing included). Court, net,
players and the depth map look right by eye. Return contact height p5/median/p95: 0.49/0.62/0.79 m.

WHAT THIS DOES NOT PROVE
- A distant ball is nearly invisible. At about 28 m it is 0.8 px in radius, a pixel is drawn only if its centre falls
  inside the disc, and the 9 blur samples each add 1/9 opacity. Real cameras spread the ball over the pixels it
  partly covers. Distant lines show gaps for the same reason. This would judge the depth model and the tracker
  unfairly, so it is the next plan (anti-aliasing).
- Contact height is still lowish, because the simulated shots are flat (0.35–0.95 m over the net) and bounce low.
  It will be adjusted in the same plan.
- Plain colours, no lighting or shadows: frames are cartoon-like, not photoreal.

WHAT YOU NEED TO DO
Nothing; the lead merges it (side project, owner's standing OK).
