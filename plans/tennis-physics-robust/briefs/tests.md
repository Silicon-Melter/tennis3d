Write tests for interface.md in tests/test_physics_robust.py. Read tennis3d/physics_fit.py, tests/test_physics_fit.py
and the simulator modules first. Ground truth: rng = np.random.default_rng(seed); rally = generate_rally(rng);
cam = sample_broadcast_camera(rng); obs = observe(rally, cam, rng, ...). Use seeds from 100000 upward (other seed
ranges are reserved for independent checks). Per-rally RMSE = tennis3d.metrics.rmse_3d over frames from the first
true hit on.

- Realistic noise (pix_sigma=1, dropout=0.1, false_pos_rate=0.02, hit_time_jitter=0.005), true camera, 40 rallies:
  the max per-rally RMSE is < 1.0 m, the 90th percentile < 0.25 m, the median < 0.15 m.
- Bounce recovery in the same 40 rallies: for every shot except each rally's last, the shot's ShotFit.bounce_xyz is
  within 0.5 m of the true first bounce of that shot in at least 97% of those shots.
- Heavy noise (pix_sigma=2, dropout=0.3), true camera, 30 rallies: 90th percentile < 0.6 m, max < 2.0 m.
- Noise-free, 10 rallies: every rally RMSE < 0.02 m (unchanged guarantee).
- assume_bounce=False is accepted and returns a FitResult of the same shapes.
- Runtime: the mean over the 40 realistic rallies is under 15 s per rally (measure with time.perf_counter; be generous
  with the machine: assert < 20 s).

The file may take up to ~15 minutes; keep rally counts as stated.
