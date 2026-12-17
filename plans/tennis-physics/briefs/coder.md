Implement interface.md: tennis3d/calib.py and tennis3d/physics_fit.py.

Purpose: method B for monocular 3D tennis-ball reconstruction, the classical-CV answer to a viral LLM demo. It must be
accurate (exact on noise-free input) and robust to tracker noise, missed frames, false detections and audio timing
error. Reuse tennis3d.physics.simulate_flight and bounce for the forward model so the physics is identical to the
simulator; do not re-implement physics.

Notes
- numpy, scipy only (cv2 is installed but not needed). Use scipy.optimize.least_squares with x_scale / bounds where it
  helps, tight tolerances for the noise-free case (xtol/ftol around 1e-10), and a robust loss.
- The forward model inside the optimiser must be smooth enough for finite differences: simulate with a fixed small
  dt (e.g. 2 ms) and the exact ground-contact interpolation the simulator already provides; evaluate positions at
  frame times by interpolation of the simulated trajectory.
- Multi-start initialisation as described; keep the best cost. Guard against a launch that never reaches a frame.
- Keep a rally under ~10 s on one CPU core. Docstrings with units; no prints in library code.
