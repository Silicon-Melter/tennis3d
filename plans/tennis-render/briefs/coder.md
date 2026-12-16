Implement interface.md: (1) the contact-height change in tennis3d/rally.py, changing nothing else there, and
(2) the new module tennis3d/render.py (constants, render_background, player_positions, render_frame, render_rally,
and the `python -m tennis3d.render` CLI via argparse).

Purpose: broadcast-style synthetic video with an exact depth map per frame, used to test monocular depth models and
ball trackers. Geometric exactness matters most: line positions, depth = camera-frame Z, ball disc size.

Notes
- Vectorised numpy for the background (ray-plane intersections for ground and net, cylinders for posts); compute it
  once per camera. Per frame, touch only the bounding boxes of the ball streak and the players.
- Use cv2 only for writing/reading video. Keep randomness on the passed rng.
- Every existing test in tests/ must keep passing (tennis-sim's suite covers rally.py).
- Docstrings with units; no prints in library code.
