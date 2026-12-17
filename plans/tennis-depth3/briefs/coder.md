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
