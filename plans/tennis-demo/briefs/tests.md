Write tests for interface.md in tests/test_demo.py. Read tennis3d/demo.py's interface (not code), render.py, rally.py, camera.py,
court.py, tests/test_run_clip.py (how a rendered clip and results are built). CPU only, no ffmpeg in the container. Expected values
from your own construction (simulator truth or hand geometry), never from the code under test.

- shot_stats on hand-built paths at 50 fps: constant-velocity launch of 30 m/s -> speed_kmh 108 within 1%; a path crossing y=0 at
  x=0, z=1.5 -> clearance 1.5-0.914 within 1 cm; a bounce at (4.0, 8.0) -> in, margin 0.115 within 1 cm; at (4.3, 8.0) -> out,
  margin -0.185; NaN rows tolerated.
- draw_ball / draw_path / draw_bounces: on a blank image with Camera.look_at, the pixel at cam.project(p) changes colour and a pixel
  50 px away does not; draw_bounces uses green for in and red for out.
- view_camera: deterministic; the court centre projects inside the image for t in 0..30 s.
- compose_frame on a rendered frame (render_frame of a simulated rally, 640x360 source) with a results dict built from truth in
  run_clip's layout: output shape (1080,1920,3) uint8; the left panel away from the ball (a 100x100 region you choose with no
  overlay) matches the resized source frame (mean abs diff < 4); the current ball is drawn near the projected truth (scaled to the
  panel) within 3 px.
- demo_video.py end to end (subprocess) on a 2-3 s rendered clip written with cv2.VideoWriter: output opens with cv2, frame size as
  --size, frame count = N without --slowmo and N + (k-1) * frames in [t0,t1) with it; exit 2 on a malformed --slowmo.
Keep the file under 6 minutes.
