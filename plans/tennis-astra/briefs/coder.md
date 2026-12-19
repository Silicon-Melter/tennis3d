Implement interface.md: tennis3d/video_front.py and scripts/run_clip.py.

Purpose: run our tennis 3D methods on a real or generated broadcast-style clip (first target: OpenAI's AI-generated Astra demo,
1920×1080, 24 fps, fixed camera behind the near baseline, blue hard court, optic-yellow ball). Classical computer vision only, no
learned detectors: this repository's point is that simple, checkable methods do the job.

Notes
- The real clip's ball is optic yellow on a blue court, about 8–20 px wide, with motion blur. Pick the colour test in a chroma space
  (e.g. HSV hue and saturation, or normalised rg), parameterised by ball_rgb, so both the renderer's ball (205,220,60) and the real ball pass.
- Players wear pink and white, and the crowd sits at the image edges. The foreground-and-colour test plus temporal gating should reject them.
- Scripts put the repository root on sys.path. Print progress every 100 frames.
- Docstrings with units and shapes; no prints in library code.
