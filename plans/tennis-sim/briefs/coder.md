Implement the tennis simulator package `tennis3d/` exactly as specified in interface.md (it is the contract; names,
signatures, array shapes, key names and conventions must match). Files: tennis3d/__init__.py, court.py, physics.py,
camera.py, rally.py, observe.py, dataset.py, metrics.py.

Purpose: exact 3D ground truth of tennis rallies seen by one broadcast camera, for benchmarking monocular 3D ball
reconstruction methods later. Correct physics matters more than speed, but generating one rally must take well
under a second on a CPU.

Notes
- Only numpy and scipy (plus the standard library). No OpenCV in this plan.
- RK4 with exact ground-contact interpolation as described; the bounce model as written (Brody-style slide or roll).
- Shot launch solving in rally.py: scipy.optimize (least_squares or root) on the launch velocity against the target
  bounce point; check net clearance on the simulated path; resample the shot on failure (bounded number of tries,
  then resample the whole rally). Keep every random draw on the passed rng so a seed reproduces a rally exactly.
- `python -m tennis3d.dataset` CLI via argparse in dataset.py (`if __name__ == "__main__"`).
- Write docstrings with units. No print statements in library code.
