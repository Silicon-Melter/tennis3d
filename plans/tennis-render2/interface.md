# Interface: tennis-render

Builds on `tennis3d/` from plan tennis-sim (court frame, `Camera`, `Rally`, `Event`, constants). Read those modules first.
Images are uint8 RGB `(H, W, 3)`, depth maps are float32 `(H, W)`. Depth means the **camera-frame Z** (metres) of the
nearest visible surface at the pixel centre; `inf` where nothing is hit (sky).
Integer pixel (u, v) (column u, row v) is the point (u, v) in `Camera.project` coordinates, so its ray is
`cam.ray([[u, v]])` and `rgb[v, u]` is its colour.

## 1. Contact-height fix in `tennis3d/rally.py`
Today a return is struck where the ball crosses a random y beyond its bounce, so contact is low (median 0.45 m).
Change only how the next hit point is chosen after an in-bounce:
- Draw `h_hit ~ U(0.6, 1.3)`.
- Find the post-bounce apex. Then take the first time after the apex when the ball centre falls to `h_hit`. If the
  apex is below `h_hit`, hit at the apex.
- If that point lies beyond `|y| > HALF_LENGTH + 6`, resample the shot.
Everything else in `generate_rally` and every documented field stays as it is. All tennis-sim tests must still pass.

## 2. `tennis3d/render.py`
Constants: `BALL_COLOR = (205, 220, 60)`, `LINE_COLOR = (245, 245, 245)`, `COURT_COLOR = (40, 90, 160)` (hard court
inside the doubles lines, plus a 3 m run-off behind each baseline and 2 m at each side), `SURROUND_COLOR = (50, 120, 70)`
(ground elsewhere), `NET_COLOR = (25, 25, 25)`, `SKY_COLOR = (170, 200, 230)`.
Line widths: 0.05 m, except baselines at 0.10 m. Lines are centred on their coordinates: the doubles and singles
sidelines, the baselines, the service lines (between the singles sidelines), the centre service line (between the two
service lines), and a 0.10 m centre mark on each baseline.

`render_background(cam, rng=None) -> (rgb, depth)`
- Per pixel, cast the ray. The ground (z = 0) is hit if the direction's z < 0. The colour comes from the court
  layout above. If an rng is given, add mild per-pixel texture noise (±8 levels) to the ground colours.
- The net is the plane y = 0 for |x| <= NET_POST_X, from z = 0 up to `net_height(x)`. Its top 0.05 m is a white tape.
  The net body is drawn as `NET_COLOR` blended 50/50 with whatever is behind it, but its **depth is the net's**.
- Two posts: vertical cylinders of radius 0.04 m at x = ±NET_POST_X, from z = 0 to 1.07, NET_COLOR.
- Sky (no hit): SKY_COLOR, depth inf.
- Vectorised numpy. The background is computed once per camera.

`player_positions(rally) -> (near (N,3), far (N,3))`
- Each player's feet on the ground (z = 0). A player stands at the xy of each of their own hits at that hit's time.
  Between their hits, move linearly in xy. Before their first hit and after their last, hold still. If a player never
  hits, stand at x = 0, `y = ±(HALF_LENGTH + 1)`.
- The near player is the one with y < 0 at their hits.

`render_frame(cam, background, ball_xyz, ball_vel, fps, players=None, shutter=0.5) -> (rgb, depth)`
- Start from copies of the background.
- Players, if given as `(near_xyz (3,), far_xyz (3,))` foot positions for this frame: each is an upright box 0.5 m wide (across x), 0.3 m deep and 1.8 m tall
  centred on the feet, filled with a flat colour (near (200, 60, 60), far (230, 230, 230)). It is drawn with a per-pixel
  depth test against the background (net included) and the ball.
- Ball: a sphere of radius BALL_RADIUS. Motion blur: average K = 9 sub-positions
  `ball_xyz + ball_vel * s`, with s evenly spaced over `[-shutter/(2 fps), +shutter/(2 fps)]`. At each sub-position,
  draw the sphere's exact projected disc (radius `f * r / Zc`, centred on its projection), then alpha-average the 9
  layers over the background. Depth: wherever the sharp (s = 0) disc covers a pixel and is nearer, use the sphere's
  front-surface depth at that pixel. If ball_xyz is NaN or behind the camera, draw no ball.
- The ball is depth-tested against the net and players: it is hidden where they are nearer.

`render_rally(rally, cam, out_dir, rng=None, players=True, shutter=0.5) -> dict`
- Writes `out_dir/video.mp4` (OpenCV mp4v, rally.fps, cam size) and `out_dir/depth.npz` (key `depth`,
  float16, shape (N, H, W)). Returns `{"video": path, "depth": path, "frames": N}`.
- CLI: `python -m tennis3d.render --rally FILE.npz --out DIR` renders a rally saved by `dataset.save_rally`, using its
  camera and `xyz_gt`. The velocity comes from central differences of `xyz_gt` (one-sided at the ends).

Speed: at 1280×720, `render_frame` takes < 60 ms on a desktop CPU core. The background is not recomputed per frame.
