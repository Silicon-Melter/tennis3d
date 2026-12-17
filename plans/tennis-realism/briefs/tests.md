Write tests for interface.md (read it, and tennis3d/render.py, rally.py, camera.py). Compute expected values from
geometry in the test (projection, ray-plane intersection, disc areas), never by running the code to get the answer.
Cameras: point each camera at what a check samples, and assert your preconditions (inside the image with a 10 px
margin; the thing you measure is resolvable as stated) before asserting on values. If a precondition could fail for a
correct renderer, change the camera, not the tolerance.

tests/test_render_aa.py
- Ink conservation, static ball: choose a camera and ball distance so the disc radius is 0.6–0.9 px. For sub-pixel
  offsets of the projected centre (0, 0.25, 0.5 px in u and v; move the ball slightly to get them), the sum over the
  pixels around the ball of alpha (recovered per channel as (rgb − background_rgb) / (BALL_COLOR − background_rgb),
  using a channel where the difference is ≥ 60, over a flat-coloured background region) equals π r_px² within 15%,
  and the sums for the different offsets agree within 15% of each other.
- Same for a larger ball (radius 3–5 px): within 5%.
- Moving ball (30 m/s across the view, shutter 0.5): the total alpha matches the static total within 15%, and it is
  spread over more pixels.
- A visible tiny ball has the ball's depth at the pixel nearest its projected centre (within 1 cm of Zc − r).
- Thin line continuity: pick a camera in which a sideline is 0.4–0.8 px wide in the image. At 10 points evenly along
  a 2 m stretch of it, sum the line coverage across a 7-px cross-section perpendicular to the line (coverage =
  (rgb − COURT_COLOR)/(LINE_COLOR − COURT_COLOR) on one channel with a large difference). Each sum equals the line's
  projected width in px within 35%, and none is below 50% of it (no gaps).
- Depth is camera-frame Z off-axis: use a wide camera (f about 300 px, 320×180) aimed at the court. At ≥ 3 ground
  pixels within 20 px of the image corners (assert they hit the ground, and that the net and posts are not in front),
  the depth equals the camera-frame Z of the ray-ground intersection within 0.5%. Also assert that Z differs from the
  ray length by more than 3% there, so the test can tell the two apart. Do the same for one off-centre net-body pixel.
- Depth stays point-sampled: away from edges, the background depth equals the pixel-centre camera Z (0.5%).
- Colours far from any edge are unchanged (court, surround, sky within the old tolerances).

tests/test_rally_realism.py (100 seeded rallies unless stated)
- Net clearance of the ball centre above net_height(x), from tennis3d.metrics.net_crossings over the rally samples:
  median between 0.7 and 1.6 m; every crossing at least BALL_RADIUS + 0.05 − 0.03 (allowing for sampling between frames).
- Return contact height (every hit except each rally's first): median between 0.8 and 1.25 m; at least 85% between
  0.5 and 1.6 m.
- generate_rally is still deterministic for a seed; post-hit speed p95 below 60 m/s.

Keep the suite under 2 minutes. numpy, scipy, opencv-python-headless, pytest only.
