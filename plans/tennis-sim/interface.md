# Interface: tennis-sim

Package `tennis3d/` (Python 3.12, numpy, scipy). Units: metres, seconds, radians. Arrays are numpy float64.

## Court frame
Origin at the centre of the court on the ground. x runs across the court, y along it, z up (right-handed).
Baselines at y = ±11.885. Doubles sidelines at x = ±5.485, singles sidelines at x = ±4.115. Service lines at y = ±6.40.
The net is the plane y = 0. The camera side is y < 0 ("near"), the other side is y > 0 ("far").
`xyz` always means the **ball centre**. The ball touches the ground when z = BALL_RADIUS.

## `tennis3d/court.py`
Constants: `HALF_LENGTH = 11.885`, `DOUBLES_HALF_WIDTH = 5.485`, `SINGLES_HALF_WIDTH = 4.115`, `SERVICE_LINE_Y = 6.40`,
`NET_HEIGHT_CENTER = 0.914`, `NET_HEIGHT_POST = 1.07`, `NET_POST_X = 6.40`.

`COURT_KEYPOINTS_3D`: array (14, 3), all z = 0, in this order:
| i | point | x | y |
|---|---|---|---|
| 0, 1 | far doubles corners, left/right | -5.485, +5.485 | +11.885 |
| 2, 3 | near doubles corners, left/right | -5.485, +5.485 | -11.885 |
| 4, 5 | far singles corners | -4.115, +4.115 | +11.885 |
| 6, 7 | near singles corners | -4.115, +4.115 | -11.885 |
| 8, 9 | far service line × singles sidelines | -4.115, +4.115 | +6.40 |
| 10, 11 | near service line × singles sidelines | -4.115, +4.115 | -6.40 |
| 12 | far centre service T | 0 | +6.40 |
| 13 | near centre service T | 0 | -6.40 |

`NET_TOP_POINTS_3D`: array (3, 3): `[[-6.40, 0, 1.07], [6.40, 0, 1.07], [0, 0, 0.914]]`.

`net_height(x) -> float | ndarray`: `0.914 + (1.07 - 0.914) * min(|x|, 6.40) / 6.40`.

`is_in(bounce_xy, receiving_side: int) -> bool`. Singles rules for rally shots, no serves. `receiving_side` is +1 (far)
or -1 (near). In means all three of these hold: `sign(y) == receiving_side`,
`|x| <= SINGLES_HALF_WIDTH + BALL_RADIUS`, and `|y| <= HALF_LENGTH + BALL_RADIUS`. A ball that touches the line is in.

## `tennis3d/physics.py`
Constants: `G = 9.81`, `BALL_MASS = 0.057`, `BALL_RADIUS = 0.0335`, `AIR_DENSITY = 1.21`, `DRAG_COEFF = 0.55`.

`@dataclass BallParams`: `mass=BALL_MASS`, `radius=BALL_RADIUS`, `air_density=AIR_DENSITY`, `drag_coeff=DRAG_COEFF`,
`magnus=True`, `restitution=0.75`, `friction=0.6`.

`acceleration(vel (3,), spin (3,), params) -> (3,)`: the sum of
- gravity `(0, 0, -G)`;
- drag `-(k_d / m) * |v| * v` with `k_d = 0.5 * rho * drag_coeff * A` and `A = pi * r^2`;
- if `params.magnus` and `|spin| > 0` and `|v| > 0`, Magnus: magnitude `0.5 * rho * C_L * A * |v|^2 / m`, with
  `C_L = 1 / (2 + |v| / (r * |spin|))`, pointing along `spin × v` (unit vector).

Spin is the angular velocity vector in rad/s in the court frame, and it stays constant in flight. Example: a ball moving
+y with spin (-w, 0, 0), w > 0, has topspin, so its Magnus force points down.

`simulate_flight(pos0, vel0, spin, params, dt=1e-3, t_max=10.0, stop_at_ground=True) -> (t (M,), pos (M,3), vel (M,3))`
- Fixed-step RK4. `t[0] = 0`, `pos[0] = pos0`.
- With `stop_at_ground`, the flight ends at the first ground contact (z = radius). The **last sample is the exact
  contact point**: interpolate within the step so that `pos[-1, 2] == radius` to within 1e-9, and `t[-1]` is the contact time.

`bounce(vel_in (3,), spin_in (3,), params) -> (vel_out, spin_out)`
- Vertical: `vz_out = -restitution * vz_in` (vz_in < 0).
- Horizontal: the contact point's velocity is `u = v_xy + (spin × (0, 0, -r))_xy`. The friction impulse J opposes u.
  Its size is `min(friction * (1 + restitution) * |vz_in|, (2/7) * |u|)`: either sliding or reaching rolling.
  Then `v_xy_out = v_xy - J * u_hat`, and spin changes by `(5 / (2 r²)) * ((0,0,-r) × (-J * u_hat, 0))`
  (a solid sphere's moment of inertia is 2/5 m r²). When `J = (2/7)|u|`, the contact point's horizontal velocity after
  the bounce is zero (rolling).
- With `friction = 0`, the horizontal velocity and the spin do not change.

## `tennis3d/camera.py`
`@dataclass Camera`: `K (3,3)`, `R (3,3)`, `t (3,)`, `width: int`, `height: int`. World to camera: `Xc = R @ Xw + t`.
The camera looks along its +z, image u to the right and v down.
- `project(X (N,3)) -> uv (N,2)`: pinhole, no distortion. A point with `Xc_z <= 0` gives NaN.
- `center() -> (3,)`: `-R.T @ t`.
- `ray(uv (N,2)) -> (origin (3,), dirs (N,3))`: unit directions in the court frame.
- `Camera.look_at(eye, target, f, width, height, up=(0,0,1), roll=0.0)`: principal point at
  `(width/2, height/2)`, square pixels, focal length f in pixels.
- `sample_broadcast_camera(rng, width=1280, height=720) -> Camera`: eye x in [-1.5, 1.5],
  y in [-HALF_LENGTH-18, -HALF_LENGTH-6], z in [4, 12]. Target (U(-0.5,0.5), U(-2,4), 0). Roll in ±1°.
  Then choose f as the largest value that keeps all 14 court keypoints and the 3 net-top points inside the image with a
  5% margin on every side, times U(0.85, 1.0).

## `tennis3d/rally.py`
`@dataclass Event`: `kind` ("hit" | "bounce"), `time: float` (exact, not snapped to a frame), `frame: int` (nearest
sample), `xyz (3,)`, `is_in: bool | None` (bounces only).
`@dataclass Rally`: `fps`, `t (N,)` with `t[i] = i / fps`, `xyz (N,3)`, `vel (N,3)`, `spin (N,3)`,
`events: list[Event]` in time order, `shot_is_in: list[bool]` (one entry per shot, set by its first bounce).

`generate_rally(rng, fps=50.0, n_shots=(2, 6), p_out=0.1, params=None) -> Rally`
- The first hitter stands at y in [-13, -11] (near), x in [-3, 3], and hits at a contact height in [0.4, 1.6].
  Players alternate sides.
- Each shot gets a target bounce point. In-shots land inside the receiving singles court, at least 0.3 m from its lines.
  The last shot of a rally is out with probability `p_out`, landing 0.1–1.5 m outside a singles line (side or back).
  Every other shot is in. Topspin is 0–400 rad/s, sometimes slice (backspin) 0–200 rad/s, and the spin axis is
  perpendicular to the direction of travel.
- Solve for the launch velocity (any root finder or least squares) so the first bounce lands within 0.05 m of the
  target and the ball centre clears the net by at least `BALL_RADIUS + 0.05` above `net_height(x)` where it crosses y = 0.
  If no solution is found, resample the shot.
- After the bounce, the ball flies on (simulate again from the bounce output). The next hit happens when it crosses the
  next hitter's y, at whatever height it has there. After an out shot or the final shot, the ball flies on until it
  bounces a second time or 1.5 s passes, and the rally ends.
- The trajectory is simulated at `dt <= 1 / (10 * fps)` and then sampled at `t = i / fps`.
- Deterministic for a given rng seed.

## `tennis3d/observe.py`
`@dataclass Observation`: `uv (N,2)` (NaN where missing), `conf (N,)` (0 where missing), `is_false_pos (N,) bool`,
`court_kp_uv (14,2)`, `net_kp_uv (3,2)`, `hit_times (H,)`.

`observe(rally, cam, rng, pix_sigma=0.0, dropout=0.0, false_pos_rate=0.0, kp_sigma=0.0, hit_time_jitter=0.0) -> Observation`
1. `uv = cam.project(rally.xyz)` plus N(0, pix_sigma²) on each coordinate. A frame outside the image or behind the
   camera is missing.
2. Each visible frame goes missing with probability `dropout`.
3. Each remaining frame becomes a false positive with probability `false_pos_rate`: its uv is replaced by a uniform
   pixel, `conf ~ U(0.3, 1)`, and `is_false_pos = True`. True detections have `conf = 1`.
4. Keypoints: project the true keypoints and add N(0, kp_sigma²).
5. `hit_times`: the true hit times plus N(0, hit_time_jitter²). This stands in for an audio onset detector.
- With all noise set to 0, `uv` equals `cam.project(rally.xyz)` exactly on every in-image frame.

## `tennis3d/dataset.py`
`save_rally(path, rally, cam, obs)` writes one `.npz` with these keys: `t`, `xyz_gt`, `uv_gt` (noise-free projection),
`uv_obs`, `conf`, `is_false_pos`, `visible` (in-image mask before dropout), `event_kind` (array of str), `event_time`,
`event_frame`, `event_xyz`, `event_is_in` (-1 for none, 0 out, 1 in), `K`, `R`, `t_cam`, `fps`, `img_size` ([w, h]),
`court_kp_uv`, `net_kp_uv`, `hit_times`.
`load_rally(path) -> dict` returns exactly those keys.
`make_dataset(out_dir, n, seed, **observe_kwargs) -> list[Path]` writes `rally_00000.npz` … and draws one camera per
rally. CLI: `python -m tennis3d.dataset --out DIR --n N --seed S [--pix-sigma …] [--dropout …]`.

## `tennis3d/metrics.py`
- `rmse_3d(pred (N,3), gt (N,3)) -> float`: over frames where pred is finite. Returns NaN if no frame is finite.
- `coverage(pred) -> float`: the fraction of frames where pred is finite.
- `match_bounces(pred_xy (M,2), gt_xy (K,2), max_dist=2.0) -> (errors (k,), n_missed, n_spurious)`: Hungarian
  matching on Euclidean distance. Pairs farther apart than max_dist count as missed and spurious.
- `inout_accuracy(pred_calls, gt_calls) -> float`.
- `net_crossings(xyz (N,3), t (N,)) -> list[(time, x, clearance)]`: wherever y changes sign between samples, linearly
  interpolate the crossing. `clearance = z - net_height(x)`, measured at the ball centre.
- `summarize(pred_xyz (N,3), gt: dict from load_rally, pred_bounces_xy (M,2) | None = None) -> dict` with keys `rmse_m`, `coverage`, `bounce_err_m_mean`, `bounce_missed`,
  `bounce_spurious`, `netclear_err_m_mean` (bounce keys are NaN/0 when pred_bounces_xy is None; net clearance error
  pairs each gt crossing with the nearest pred crossing in time).

Every public function above is importable as `from tennis3d.<module> import <name>`.
