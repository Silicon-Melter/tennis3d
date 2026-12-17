# Interface: tennis-physics-robust

Change only `tennis3d/physics_fit.py` (from plan tennis-physics). Read it, and `tests/test_physics_fit.py`, first.
Every documented function, signature and output stays the same, plus one new keyword below.

## The failure to fix
On rallies the tests never used, the fit is good in the median (10 cm 3D error with realistic noise) but sometimes
fails by metres. Every such failure is a shot that really bounced, fitted with **no ground contact**: a bounce-free
flight at the wrong depth. Most are the rally's first shot, which has no previous shot to link to. The following
shot then inherits the error through the link (the `previous` prior), with 1–5 m errors. Measured: 1 of 30 rallies
with realistic noise, 4 of 20 with heavy noise (2 px, 30% missed frames).

## Required behaviour
`fit_rally(uv, conf, cam, fps, hit_times, params=None, *, assume_bounce=True)`
- With `assume_bounce=True` (the default), every shot except the last must be fitted with at least one ground contact
  before the next hit time, unless no such fit exists. In this sport, rally shots bounce before the opponent hits.
  If the best fit of such a shot has no contact, search bounce-anchored starts more widely (for example, candidate
  bounce frames across the shot rather than only the two largest 2D kinks). Keep the best fit that has a contact.
  Keep a bounce-free fit only if every bounced fit's cost is more than 2× worse.
- The link to the previous shot is used only when that shot's fit is trustworthy: it has a contact, and its rms_px
  is at most 3 px. Otherwise the next shot is fitted without the link.
- After all shots are fitted, if a shot's fitted end point and the next shot's fitted launch point (at the audio hit
  time) are more than 0.5 m apart, refit the shot with the larger rms_px using the other's point as the link, and
  keep the refit if its cost does not get worse by more than 10%.
- `assume_bounce=False` keeps today's behaviour (for volleys in real footage).
- Speed: at most 15 s per rally of about 300 frames on one CPU core.
