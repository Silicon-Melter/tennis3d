Implement interface.md: tennis3d/lift_data.py (numpy only), tennis3d/lift.py (torch), scripts/train_lift.py,
scripts/eval_lift.py.

Purpose: method C for monocular 3D tennis-ball reconstruction, a learned lifting network trained only on simulated
rallies, compared fairly with the physics method B on the same inputs (never the true camera).

Notes
- Data generation is CPU-bound (about 0.05–0.15 s per rally). Use a torch DataLoader with workers over RallyStream
  and persistent_workers; the training script should reach several batches of 64 per second with 24 workers.
- The validation set (200 rallies, seed 424242) is generated once at the start and kept in memory.
- Scripts put the repository root on sys.path. Print a progress line every 200 steps (step, loss parts, steps/s).
- Docstrings with units and tensor shapes; no prints in library code.
