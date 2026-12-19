# Interface: tennis-astra (classical video front end and a real-clip run)

Builds on `tennis3d/` (court, camera, calib, render, physics_fit, lift, hybrid, metrics, bench). Read them first.
OpenCV (`cv2`, headless) and scipy are available. ffmpeg is NOT in the test container: read video with
`cv2.VideoCapture`, write video with `cv2.VideoWriter` (mp4v), and take audio as a mono WAV file path (`scipy.io.wavfile`).

## `tennis3d/video_front.py`
- `refine_keypoints(frame_rgb (H,W,3) uint8, rough_court_kp (14,2), rough_net_kp (3,2) | None) -> (court_kp (14,2), net_kp (3,2)|None, info dict)`.
  - Find white-line pixels: bright and low saturation, thinned or weighted by line response.
  - Starting from the homography of the rough marks to `COURT_KEYPOINTS_3D[:, :2]`, refine the homography so the projected
    court-line model lies on the line pixels, for example by iterated closest point or chamfer distance. Project the 14 keypoints with it.
  - Net points are optional: if given, snap each to the nearest net-tape pixel row within 20 px, using the tape's top edge.
  - `info` has `"line_rms_px"`: the rms distance from the line pixels used to the model lines.
- `detect_ball(frames: iterable of (H,W,3) uint8 RGB, *, ball_rgb=(205,220,60), min_area=2, max_area=400, background=None) -> (uv (N,2) float, conf (N,) float)`.
  - Static camera. The background is the per-pixel median over a sample of frames (or the given one).
  - Candidates are connected components of (foreground difference AND colour close to ball_rgb in a chroma space), with area in range.
  - Pick one per frame by temporal gating: nearest to a constant-velocity prediction from the last two picks, else the most
    ball-coloured blob. No pick gives NaN uv and conf 0. conf is in (0, 1].
  - Must handle 1920×1080: subsample the background frames.
- `audio_hits(wav_path, *, min_gap_s=0.35, top_db=12) -> np.ndarray` of onset times in seconds.
  - A high-frequency energy or spectral-flux onset detector; peaks more than top_db above the median floor, at least min_gap_s apart.
  - Returns sorted times.

## `scripts/run_clip.py`
`python scripts/run_clip.py --video V --wav W --rough KP.json --ckpt C.pt --out DIR [--frames a:b] [--hits t1,t2,...] [--fps F]`
- KP.json holds `court_kp_uv` (14×2) and `net_kp_uv` (3×2) rough marks in pixels.
- Steps:
  1. Refine the keypoints on the median background frame, then calibrate with `calib.calibrate`.
  2. `detect_ball` over all frames.
  3. Hit times: `audio_hits`, unless `--hits` is given.
  4. Run B (`physics_fit.fit_rally`), C (`lift.reconstruct`) and H (`hybrid.fit`) with the same inputs as the benchmark.
- Writes `DIR/results.json` with:
  - `fps`, `img_size`, `court_kp_uv`, `net_kp_uv`, `calibration_error_px` (`calib.calibration_error`), `line_rms_px`;
  - `uv`, `conf`, `hit_times`;
  - per method: `xyz` (N×3, null for NaN), `seconds`, and for B and H `shots` (per shot: t_hit, rms_px, n_obs, bounce_xyz or null)
    and `bounces` (each with xyz, the receiving side, `is_in`, and `line_margin_m`: signed distance to the nearest singles
    boundary, positive inside);
  - `fit_stats` for H.
- Also writes:
  - `DIR/overlay.mp4`: the video with the detected ball (small circle) and the reprojection of H's path as a fading trail (last 0.5 s),
    plus B and C as thin trails;
  - `DIR/overhead.png`: a court from above with the three paths and the bounces, in/out coloured;
  - `DIR/side.png`: height along the court with the net.
- Prints a summary: calibration error, detection rate, hits, per-method shot rms, and bounces with their calls and margins.
