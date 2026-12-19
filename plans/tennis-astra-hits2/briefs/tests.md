Write tests for interface.md in tests/test_track_hits.py. Read tennis3d/video_front.py, scripts/run_clip.py, tennis3d/render.py,
rally.py, camera.py and tests/test_run_clip.py (fixture style) first. CPU only, no ffmpeg. Expected values come from your own
construction, never from the code under test.

- track_hits on the projected true track:
  - rallies from generate_rally (2–4 seeds, fps 25 and 50, n_shots (3, 5));
  - camera `Camera.look_at([0.7, -26, 9], [0, -1, 0], 400, 640, 360)` or sample_broadcast_camera with a fixed seed;
  - uv = projection of rally.xyz plus 1 px Gaussian noise, with 10% of frames NaN;
  - court_kp_uv = projected keypoints.
  Every true hit after the first is found within 1.5 frames, with the right side, and the number found equals the number of true hits
  after the first, ±0. The serve, the first hit, may be missed.
- With audio_onsets = true hit times plus true bounce times, all with 3 ms jitter: the matched hits snap to within 10 ms of the true
  hit times, and no bounce time is returned.
- Scenery: detect_ball on about 40 rendered frames, with a static yellow disc (ball colour, 12 px) painted at a fixed image
  position away from the ball's path on every frame: the static disc is never returned while the moving ball is visible
  (every detection is within 10 px of the true ball or NaN).
- run_clip end to end on a rendered 3-shot clip whose WAV has clicks at the hits AND the bounces, without --hits: the printed and
  JSON hit times are within 0.05 s of the true hits after the first, with no bounce times. Allow 8 minutes.
