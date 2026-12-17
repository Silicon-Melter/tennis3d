# Interface: tennis-realism

Changes to `tennis3d/render.py` and `tennis3d/rally.py` (from plans tennis-sim and tennis-render2). Every documented
function, signature and output stays the same. Read both modules first. Everything not mentioned here is unchanged.

## 1. Anti-aliasing (render.py)
A real camera pixel records the average light over its area, so a ball or a line smaller than a pixel still shows as
a partial blend. Today pixels are point-sampled at their centres: a distant ball (radius < 1 px) almost vanishes and
thin distant lines break into dashes. Change that as follows.

- **Background colour:** each pixel's colour is the mean over an S×S grid of sub-pixel samples (S = 3, offsets
  (k + 0.5)/S − 0.5 for k = 0..S−1, around the pixel's (u, v)). The ground colour, lines, net, tape, posts and sky are
  evaluated per sample. Texture noise, if an rng is given, is still one value per pixel. **Depth stays point-sampled**
  at the pixel's (u, v) exactly as now.
- **Ball colour:** for each exposure sample, a pixel's coverage is the fraction of its area inside the projected disc,
  computed with S_b × S_b sub-samples (S_b = 5). Sub-samples hidden by nearer scene geometry (depth test against the
  point-sampled depth of that pixel) do not count. Then alpha = mean coverage over the 9 exposure samples, and
  colour = (1 − alpha) · scene + alpha · BALL_COLOR.
- **Ball depth:** write the ball's front-surface depth at every pixel whose sharp-sample coverage is ≥ 0.5, and always
  at the pixel containing the sharp sample's projected centre (round to the nearest pixel) if the ball is nearer there.
  So a visible ball always has at least one depth pixel.
- **Players:** unchanged (point-sampled, they are large).
- Speed: `render_frame` stays under 60 ms at 1280×720 on one desktop core. `render_background` may take up to 3 s.

Consequence the tests rely on (ink conservation): for a ball fully in view and not hidden, the sum over pixels of
alpha equals the mean over exposure samples of the disc area π (f·r/Zc)² in px², within the error of 5×5 sampling.

## 2. Shot shape (rally.py)
Shots are too flat: they clear the net by 0.35–0.95 m, so bounces stay low and returns are struck at about 0.6 m.
In `_launch`, the planned clearance above `net_height(x) + BALL_RADIUS` becomes U(0.5, 1.8) m (it was U(0.35, 0.95)).
Nothing else changes: the targets, the spin ranges, the clearance check (≥ BALL_RADIUS + 0.05), the return-contact
rule (h_hit ~ U(0.6, 1.3), on the descent after the apex, or at the apex if lower), the determinism.
