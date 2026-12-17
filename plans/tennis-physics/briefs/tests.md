Write tests for camera calibration and the physics fit described in interface.md (read it, and the tennis3d modules
it builds on). Ground truth comes from the simulator: rng = np.random.default_rng(seed); rally = generate_rally(rng);
cam = sample_broadcast_camera(rng); obs = observe(rally, cam, rng, ...). Use fixed seeds so tests are deterministic.
Never compute expected values with the code under test.

tests/test_calib.py
- Noise-free keypoints from a known camera (several seeds of sample_broadcast_camera): calibrate returns a camera
  whose focal length is within 1e-4 relative, centre within 1 mm, and which reprojects all 14 court and 3 net
  points within 1e-3 px of the truth. R is a proper rotation.
- With 4 random court keypoints set to NaN (10 finite left): same result within 1e-3 relative / 1 cm.
- Fewer than 6 finite court keypoints: ValueError.
- 1 px Gaussian keypoint noise over 30 seeds: median camera-centre error < 0.5 m, median focal error < 3%.
- calibration_error is ~0 on noise-free input and close to the noise level (0.5–1.5 px) with 1 px noise.

tests/test_physics_fit.py (use the observe() noise settings named here)
- Noise-free (all noise 0), true camera, true hit times (from the rally's hit events): over 10 seeded rallies, every
  rally's 3D RMSE (tennis3d.metrics.rmse_3d over frames from the first hit on, where the fit is finite) is < 0.02 m;
  each true first-bounce xy is within 0.02 m of a fitted bounce; fitted_calls equals rally.shot_is_in.
- Realistic: pix_sigma=1, dropout=0.1, false_pos_rate=0.02, hit_time_jitter=0.005, true camera, 20 rallies: median
  RMSE < 0.25 m; median first-bounce error < 0.25 m; in/out accuracy over all shots >= 0.85; false-positive frames are
  mostly marked not inlier (>= 80% of them).
- Heavy dropout: pix_sigma=2, dropout=0.3, 20 rallies: median RMSE < 0.40 m.
- Calibrated camera: same as Realistic but with kp_sigma=1 and reconstruct(..., cam_or_kp=obs.court_kp_uv,
  img_size=(w, h), net_kp_uv=obs.net_kp_uv, hit_times=obs.hit_times): median RMSE < 0.35 m.
- Output contract: xyz shape (N,3); frames before the first hit are NaN; ShotFit fields present; a shot with fewer
  than 6 observations (blank them out) yields NaN frames and no exception.
- reconstruct with a Camera and with keypoints both work; hit times taken from `events` when hit_times is None.

The whole suite should finish within about 5 minutes on a desktop CPU; keep rally counts as stated, not larger.
