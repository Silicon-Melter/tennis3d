Write tests for interface.md in tests/test_video_front.py and tests/test_run_clip.py. Read tennis3d/render.py (render_background,
render_frame, render_rally, BALL_COLOR), camera.py, court.py and calib.py first. CPU only, no network, no ffmpeg (write video with
cv2.VideoWriter "mp4v", audio with scipy.io.wavfile). Expected values come from your own construction or the renderer's known
geometry, never from the code under test. Run Python in subprocesses without -I.

Use `Camera.look_at([0.7, -26, 9], [0, -1, 0], 400, 640, 360)` (the lead verified this camera sees the whole court in
an earlier plan) or a similar camera you check sees all 14 keypoints. Keep images small (640×360) for speed.

tests/test_video_front.py
- refine_keypoints on `render_background(cam)`: the rough marks are the true projections plus a seeded uniform ±15 px offset each.
  The result is within 2 px (median) and 4 px (max) of the true projections, and `info["line_rms_px"] < 2`.
- detect_ball on about 60 frames rendered with render_frame along a simulated flight (from tennis3d.physics or a rally from
  generate_rally), with the background from render_background:
  - median pixel error under 2 px on frames where the ball is in the image and not hidden by the net or players;
  - at least 80% of those frames detected;
  - fewer than 5% of frames with a detection more than 10 px from the truth.
- detect_ball on frames with no ball gives NaN and conf 0 on at least 95% of frames.
- audio_hits: 4 s at 48 kHz of low white noise plus a 50 Hz hum, with 5 short broadband clicks (3 ms decaying bursts) at
  known times: every click is found within 10 ms, with no extra onsets. Two clicks 0.2 s apart with min_gap_s 0.35 give one onset.
- Keep the file under 4 minutes.

tests/test_run_clip.py
- Build a short synthetic clip:
  - a rally from generate_rally with a fixed seed, at fps 25, cut to its first 2 shots;
  - rendered with render_frame at 640×360 and written as mp4v;
  - a WAV with clicks at the true hit times;
  - KP.json with rough marks = true projections ± 10 px;
  - a tiny LiftNet checkpoint from `lift.train` (steps 2, d_model 32, layers 1, heads 2).
- `scripts/run_clip.py` exits 0 and writes results.json, overlay.mp4 (readable by cv2 with the clip's frame count),
  overhead.png and side.png.
- The B path's RMSE against the rally's true xyz is under 0.3 m, and the hit times are within 0.05 s of the truth.
- results.json has the documented keys; every bounce has is_in and line_margin_m, with the sign consistent with is_in.
- Allow up to 8 minutes.
