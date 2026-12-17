Implement interface.md: tennis3d/depth_baseline.py (numpy only), tennis3d/depth_models.py (torch and transformers
imported lazily inside functions), scripts/setup_gpu_env.sh, scripts/eval_depth.py.

Purpose: a fair zero-shot monocular-depth baseline (method A) for 3D tennis-ball localisation, compared with the
physics method B on the same inputs, for a public LinkedIn post. Fairness matters: give method A its best reasonable
chance (alignment to the court plane, two read-out modes), and use the same noisy tracker input and calibrated camera
as B.

Notes
- eval_depth.py must run on CPU with --fake for smoke tests (small --n and large --every), and on a GPU with the real
  models. On the GPU, batch nothing fancy: one frame at a time, fp16, torch.inference_mode. Print progress lines.
- Render with tennis3d.render (background once per rally; render_frame per evaluated frame; a second render with no
  ball gives the true background depth at the ball pixel).
- Put repository root on sys.path inside the script so `python scripts/eval_depth.py` works without installation.
- setup_gpu_env.sh: bash, set -euo pipefail, idempotent; pip install with the venv's python.

- Every place that turns a sub-pixel uv into an array index must round and then clip to [0, w-1] x [0, h-1]
  (or skip the point if it is more than 0.5 px outside). The earlier attempt crashed on the GPU run with
  `IndexError: index 720 is out of bounds for axis 0 with size 720` in the per-frame diagnostic of eval_depth.py.
- Before finishing, run the script on CPU with --fake for 3 rallies with --every 1, so that every frame is visited.

- Your shell allows only `python3 -m pytest`, `mkdir` and `ls`. Check the scripts through pytest: write throwaway test
  files under `.board-plan/` (outside your scope, not committed) that import the module or run the script with
  subprocess, and run them with `python3 -m pytest -q .board-plan/<file>.py`.
