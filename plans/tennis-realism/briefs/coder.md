Implement interface.md in tennis3d/render.py and tennis3d/rally.py. Change nothing that the interface does not
mention. All existing tests in tests/ must keep passing.

Purpose: synthetic broadcast frames realistic enough that a monocular depth model and a ball tracker are judged
fairly. A sub-pixel ball and thin lines must appear as partial-coverage blends, as with a real camera sensor.

Notes
- Background: compute colours on an S×S sub-pixel grid in one vectorised pass (memory: 1280×720×9 samples is fine),
  then average; keep depth from the pixel-centre rays.
- Ball: supersample only inside the streak's bounding box (S_b = 5), depth-test sub-samples against the pixel's
  depth, accumulate coverage over the 9 exposure samples.
- Keep render_frame under 60 ms at 1280×720. Docstrings with units; no prints.
