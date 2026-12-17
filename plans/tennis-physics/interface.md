# Interface: tennis-physics (method B: calibration + physics state estimation)

Builds on `tennis3d/` from tennis-sim: `Camera`, `court.COURT_KEYPOINTS_3D`, `court.NET_TOP_POINTS_3D`, `court.is_in`,
`physics.BallParams`, `physics.simulate_flight`, `physics.bounce`, `physics.BALL_RADIUS`, `rally.generate_rally`,
`observe.observe`. Read them first. Court frame, units and conventions are as in those modules.

Idea (for the docstrings): a monocular 2D track is ambiguous in depth, but a ball in flight obeys known physics and
bounces on a known plane. If the camera is calibrated from the court lines, each shot from one hit to the next is
fully determined by its hit time, launch position, launch velocity and spin. We fit those few numbers so that the
simulated ball, projected into the camera, matches the 2D track. Gravity fixes the metric scale. This is the batch
(maximum-a-posteriori) form of a Kalman smoother with a nonlinear motion model, solved by shooting.

## `tennis3d/calib.py`
`calibrate(court_kp_uv (14,2), width, height, net_kp_uv (3,2) | None = None) -> Camera`
- Keypoints may contain NaN rows (missing); use the finite ones. Fewer than 6 finite court keypoints: `ValueError`.
- Model: pinhole, square pixels, zero skew, principal point fixed at `(width/2, height/2)`, no distortion. Unknowns:
  focal length f, rotation, translation.
- Steps: (1) the homography from the court plane (x, y) to pixels by normalised DLT; (2) f from the homography's
  orthogonality constraints with the known principal point; (3) R and t from `K^-1 H`, re-orthonormalised (SVD),
  with det R = +1 and the court in front of the camera; (4) refine f, R (as a rotation vector) and t with
  `scipy.optimize.least_squares` on the reprojection error of all finite court and net keypoints.
- `calibration_error(cam, court_kp_uv, net_kp_uv=None) -> float`: RMS reprojection error in pixels over the finite
  keypoints.

## `tennis3d/physics_fit.py`
`@dataclass ShotFit`: `t_hit: float`, `pos0 (3,)`, `vel0 (3,)`, `spin (3,)`, `bounce_time: float` (NaN if it never
bounces within the shot), `bounce_xyz (3,)` (NaN if none), `rms_px: float`, `n_obs: int`.
`@dataclass FitResult`: `xyz (N,3)` (NaN for frames before the first hit time), `shots: list[ShotFit]`,
`inlier (N,) bool` (observations used in the final fit).

`fit_rally(uv (N,2), conf (N,), cam: Camera, fps: float, hit_times (H,), params: BallParams | None = None) -> FitResult`
- Frame i is at time i / fps. `uv` has NaN where there is no detection. `hit_times` are approximate times of the
  racket hits (from audio), possibly off by a few milliseconds. Sort them. Shot k covers the frames in
  `[hit_times[k], hit_times[k+1])`, and the last shot runs to the end of the sequence.
- Per shot, the unknowns are `t_hit` (initialised at the audio time and kept within ±0.03 s of it), `pos0`, `vel0`,
  `spin`. The model: from `pos0` at `t_hit`, fly with `simulate_flight`, then `bounce` and fly again (repeat for every
  ground contact) until the shot's last frame. Project with `cam`. Minimise the reprojection error over the shot's
  observed frames with `least_squares`, using a robust loss (`soft_l1` or `huber`, scale about 2 px) and weights
  `conf`.
- Initialisation (needed to avoid wrong local minima): back-project the first observations of the shot to the plane
  z = 1.0 m for `pos0`. Find the frame of the shot's first bounce as the kink in the 2D track (the largest change in
  2D velocity direction), back-project it to z = BALL_RADIUS, and set `vel0` from the two points and the time between
  them, with vz from free fall. Spin starts at 0. Try a few starts (e.g. two bounce candidates × two launch heights)
  and keep the best.
- Outliers: after the first fit, drop observations whose residual is above 8 px and fit again. `inlier` reports
  which observations were used.
- A shot with fewer than 6 inlier observations gets no fit: its frames are NaN, and its ShotFit has NaN fields and
  `n_obs` set.
- `xyz` is filled by evaluating the fitted model at every frame time of its shot.

`reconstruct(uv, conf, cam_or_kp, fps, events=None, *, img_size=None, net_kp_uv=None, hit_times=None) -> (N,3)`
- The common method signature. `cam_or_kp` is a `Camera`, or a (14,2) array of court keypoints (then `img_size` =
  (w, h) is required and the camera comes from `calibrate`). Hit times come from `hit_times`, or else from the
  `events` list (entries with kind "hit"). Returns `fit_rally(...).xyz`.

`fitted_bounces(result: FitResult) -> (M,2)`: the xy of every ground contact the fitted model makes, in time order.
`fitted_calls(result: FitResult) -> list[bool]`: for each shot, `court.is_in` of its first bounce, with the receiving
side opposite to where the shot was hit (sign of `pos0[1]`).

Speed: under 10 s per rally of about 300 frames on one CPU core.
