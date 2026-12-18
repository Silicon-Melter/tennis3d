Implement interface.md:
- `init_xyz` in tennis3d/physics_fit.py, with FIT_STATS;
- tennis3d/hybrid.py;
- `call_accuracy` in tennis3d/metrics.py;
- tennis3d/bench.py.

Purpose: the final comparison of the tennis 3D methods for a public write-up. The hybrid tests whether a learned guess
plus physics refinement keeps B's accuracy at much lower cost.

Rules
- Do not change any existing behaviour of `fit_rally` when `init_xyz` is None. The existing tests (tests/test_physics_fit.py,
  tests/test_physics_robust.py) must still pass. Keep the change local: one helper that builds the start state, and one
  branch where a shot is fitted.
- Do not import torch in physics_fit.py or metrics.py.
- bench.py: multiprocessing with the "spawn" context. Each worker builds its own model from the checkpoint. Print one line per
  finished rally (condition, seed, method RMSEs).
- Docstrings with units and shapes; no prints in library code except bench's command-line entry point.
