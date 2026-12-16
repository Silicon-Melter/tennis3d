Write tests for the renderer and the contact-height fix described in interface.md (read it fully, and read the
existing tennis3d modules it builds on). Expected values must come from geometry you compute in the test (camera
projection, ray-plane intersection, camera-frame Z), never from running the renderer to get the answer.
Use small images (e.g. 320×180 or 640×360) to stay fast.

CAMERAS (important; a previous attempt failed here). A test is only valid if what it checks is actually visible and
resolvable in its own camera. For every pixel-level check:
- Build a camera aimed at the point you test (Camera.look_at with target = that point or very near it, eye 6–10 m
  away and 4–8 m up, f >= 600 px), so the point lands near the image centre. Use one camera per check if needed;
  do not reuse one wide camera for points spread over the whole court.
- Before asserting on colour or depth, assert your preconditions: the point projects inside the image with at least
  10 px margin, and a line you sample is at least 4 px wide in that camera. Run the tests against the interface in
  your head: if a precondition could fail for a correct renderer, change the camera, not the tolerance.
- Sample line colour at the projected line centre, and court/surround colour at points at least 0.5 m from any line.

tests/test_rally_contact.py
- Over 100 rallies: the median height of all hits except each rally's first is between 0.6 and 1.4 m, and at least
  90% of those hits are between 0.3 and 1.6 m; every hit position has |y| <= HALF_LENGTH + 6.
- generate_rally is still deterministic for a seed; bounces still have z = BALL_RADIUS; nets still cleared.

tests/test_render.py
- Background: rgb uint8 (H,W,3), depth float32 (H,W). For several ground points inside the court away from lines,
  the pixel nearest their projection has depth equal to the point's camera-frame Z (relative error < 1%) and court
  colour (each channel within 20 of COURT_COLOR). Points on the centre of a line (e.g. the middle of a baseline, the
  centre T) render close to LINE_COLOR when the line is at least 2 px wide in the image. A pixel above the horizon
  is SKY_COLOR with depth inf. A point on the net body at (0, 0, 0.5) has the net's depth (not the ground's, which is
  farther), and its colour is darker than the court behind it. The surround (e.g. x = 9, y = 0) is SURROUND_COLOR-ish.
- render_frame with the ball at rest at a known point in front of the camera and in clear view: the pixel at its
  projected centre is close to BALL_COLOR (within 25 per channel) and its depth ≈ Zc − r (within 1 cm). The number
  of ball-coloured pixels is close to π(f r / Zc)² (use a close camera so the disc is ≥ 6 px across; within 35%).
- Motion blur: a fast ball (30 m/s across the image) makes a streak whose extent along the projected velocity is
  larger than across it, by roughly the projected displacement over the shutter.
- A ball behind the net from the camera's view is hidden where the net tape is nearer (tape pixels stay white-ish).
- NaN or behind-camera ball: the frame equals the background.
- player_positions: shapes (N,3), z = 0, at each hit's frame the hitter stands at that hit's xy (within 1e-6 at
  the exact hit time / nearest frame tolerance of one frame of movement); near player y < 0.
- render_rally on a short generated rally at 320×180: video.mp4 opens with cv2.VideoCapture and has N frames;
  depth.npz has key depth of shape (N, H, W); the dict returned has the documented keys.
- CLI: `python -m tennis3d.render --rally f.npz --out d` works on a file from tennis3d.dataset.save_rally.

Keep the whole suite under 90 s. numpy, scipy, opencv-python-headless and pytest only.
