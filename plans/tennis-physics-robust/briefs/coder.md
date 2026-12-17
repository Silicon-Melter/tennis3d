Implement interface.md in tennis3d/physics_fit.py only. Keep every existing behaviour the current tests check (they
must all pass). The goal is robustness in the tail: no shot that really bounced may be fitted bounce-free at a wrong
depth, and one bad shot must not spoil its neighbours.

Notes
- The hidden tests use rally seeds you will not see; do not tune constants to particular seeds. Prefer principled
  changes: the bounce prior (rally shots bounce), a wider bounce-candidate search, trust gating of the link between
  shots, a neighbour consistency check.
- The forward model stays tennis3d.physics.simulate_flight + bounce.
- At most 15 s per rally on one CPU core. Docstrings with units; no prints.
