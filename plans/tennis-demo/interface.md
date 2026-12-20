# Interface: tennis-demo

New module tennis3d/demo.py and script scripts/demo_video.py. Read scripts/run_clip.py (results.json layout: top-level fps,
img_size, court_kp_uv, net_kp_uv, hit_times; per method "B"/"C"/"H": seconds, xyz (N,3 with nulls), shots [{t_hit, rms_px,
n_obs, bounce_xyz}], bounces), tennis3d/camera.py, court.py (net_height, is_in, constants), calib.py first.

## tennis3d/demo.py
- `shot_stats(xyz (N,3), fps, hit_times (H,)) -> list[dict]`, one per hit, over frames [hit_i, hit_{i+1}) (last: to N):
  `t_hit`, `speed_kmh` (3D speed of the path over its first 3 finite frames after the hit, central difference, x3.6),
  `net_clearance_m` (height minus court.net_height(x) where the path crosses y = 0, linear interpolation between
  frames; None if it does not cross), `bounce_xyz` (first frame-pair where z reaches its local minimum below 0.1 m
  and turns up, else None), `receiving_side` (+1 if the bounce y > 0 else -1), `is_in` (court.is_in), `margin_m`
  (min(4.115 - |x|, 11.885 - |y|) at the bounce; negative = out). NaN rows are skipped; never raise on NaN.
- `view_camera(t_s, width, height) -> Camera`: orbiting 3D view, eye at radius 30 m, height 12 m, azimuth starting
  behind the -y baseline and turning 40 degrees over 20 s and back (smooth), looking at (0, 0, 0.5). Deterministic.
- `draw_court(img, cam)`: court lines (white) and net (posts + top line) projected with cam; draws in place.
- `draw_path(img, cam, xyz (K,3), color, thickness=2, shadow=True)`: polyline of finite points, plus its ground shadow
  (z=0, darker) when shadow; draws in place; points behind the camera are skipped.
- `draw_ball(img, cam, p (3,), radius_px=7, color=(255,235,60))`: filled circle centred at cam.project(p).
- `draw_bounces(img, cam, bounces list of (xyz, is_in))`: ring at each bounce, green (60,220,90) in, red (240,70,70) out.
- `compose_frame(src_rgb, frame_index, ctx) -> np.ndarray (height, width, 3) uint8`, ctx from `make_context(results,
  method="H", size=(1920,1080), trail_s=0.6)`. Layout at 1920x1080 (scale proportionally for other sizes):
  left panel x 0..1151, y 0..647 = source frame resized to 1152x648, with the reprojected trail (last trail_s), the
  current ball, and bounce rings so far drawn with the clip camera (calibrated from court_kp_uv/net_kp_uv);
  right panel x 1152..1919, y 0..647 = 3D view (dark background, view_camera) with court, current shot path, ball,
  bounces so far; bottom y 648..1079: overhead court (left) with all bounces so far, and a text panel (right) with
  shot number, speed_kmh, net clearance, call and margin in cm, and method name with its runtime (results[m]["seconds"]).
- RGB throughout.

## scripts/demo_video.py
`--video V --results R --out O [--method H] [--frames a:b] [--size 1920x1080] [--slowmo t0:t1:k] [--wav W] [--title TEXT]`
- One output frame per source frame; frames with time in [t0, t1) are written k times and show a zoom inset (3x crop of
  the source around the reprojected bounce nearest in time) with the call text, e.g. "IN by 6.6 cm".
- --title: a banner over the first 3 s. --wav: mux audio with ffmpeg if found (shifted to match slow motion is NOT
  required: audio is dropped when --slowmo is used, and a note is printed). Without ffmpeg, write video only.
- Output fps = source fps. Prints frames written and seconds taken. Exit 2 on bad arguments.
