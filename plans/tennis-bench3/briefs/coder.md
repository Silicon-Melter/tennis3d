Implement interface.md in tennis3d/physics_fit.py: `pixel_noise`, and the noise-scaled acceptance in fit_rally's guided branch.

Rules
- No change to anything when `init_xyz` is None. The existing tests must all pass, including tests/test_physics_fit.py,
  tests/test_physics_robust.py, tests/test_hybrid.py and tests/test_physics_regression.py.
- numpy only. Docstrings with units and shapes.
- Do not change tennis3d/bench.py unless the run in plan.json fails because of it.
