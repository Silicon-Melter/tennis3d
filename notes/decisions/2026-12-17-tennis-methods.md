# 2026-12-17: tennis 3D from one camera: three methods on synthetic ground truth

**Decided (owner):** rebuild OpenAI's GPT-6.3 Astra tennis demo (3D ball path from a single camera) with
- A: zero-shot monocular depth (Depth Pro, Depth Anything V2 metric) at the ball pixel, plus A+ scale-aligned to the court;
- B: court calibration + physics state estimation (gravity, drag, Magnus; bounces on the ground; multiple-shooting
  least squares, the batch form of a Kalman/RTS smoother);
- C: a learned 2D-to-3D lifting network trained only on synthetic rallies.
All three are measured on our own simulator's exact 3D truth. Running Astra itself comes later, once ours works.
GPU steps (P3 depth, P4 training, P5 bench) go to the 3070, GPU 1 (owner, 2026-12-17; GPU 0 runs CARLA re-drives). CPU-only plans may run anywhere; tennis-sim runs on 4090-u24.

**Why:** no public real tennis dataset has 3D ball positions (SynthNet, Kienzle et al. and "Where Is The Ball" all fall
back to synthetic or table-tennis mocap data). OpenAI published no accuracy for its demo, so exact ground truth is the
point of the post.

**Rejected for now:** a two-phone real capture (more convincing, but needs a court day; revisit after P5); real
broadcast clips only (no 3D truth); building the PIN/password-from-video demos (privacy harm).

**Change to the approved plan:** the renderer is its own plan (tennis-render), and the container dependencies are
committed on master, because board-plan builds the test image from the base commit.
