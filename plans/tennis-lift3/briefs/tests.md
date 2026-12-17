Write tests for interface.md in tests/test_lift_data.py and tests/test_lift.py. Read the tennis3d modules first. CPU
only (torch CPU is installed); no network. Expected values from your own computation, never from the code under test.

tests/test_lift_data.py
- make_features on a hand-built small case (3 frames, one missing): exact values per documented column, including
  the missing frame's zeros, since_hit/to_hit clipping, and the keypoint block repeated on every row.
- sample_training_rally: shapes and dtype; valid starts at the first true hit; noise="none" gives features whose u, v
  columns equal the normalised projection of xyz with the dict's camera; deterministic for a seed; the noise draws stay
  within the documented ranges over 50 samples (inspect via the dict if exposed, or via feature statistics).

tests/test_lift.py
- LiftNet: output shape (B,N,3); padded frames do not change the outputs of real frames (compare a sequence alone with
  the same sequence padded in a batch, in eval mode, 1e-5); parameter count between 0.5M and 2M at defaults.
- lift_loss: exactly 0 (1e-7) when pred = xyz / TARGET_SCALE on all frames; increases with an offset; ignores pad and
  invalid frames (changing them changes nothing).
- RallyStream: the same seed gives the same first 3 items; different seeds differ.
- Overfit (proves the model, loss and optimiser are wired together, not final accuracy): with a tiny config
  (d_model 64, 2 layers) and 16 fixed rallies with noise="none", 400 AdamW steps at lr 1e-3 on CPU bring the
  training median 3D error below 0.5 m and below 10% of the error at step 0. A correct implementation reaches about
  0.28 m from about 9 m here (measured on an earlier attempt), so do not tighten these bounds. Keep it under
  3 minutes.
- train(cfg) with steps=5, batch=4, workers=0, device cpu writes last.pt; load() gives a model whose outputs equal
  the trained model's (eval mode).
- reconstruct refuses a Camera (ValueError) and returns (N,3) with NaN before the first hit for keypoint input.
- scripts/train_lift.py --steps 3 --batch 2 --workers 0 --out tmp --device cpu exits 0 (subprocess, sys.executable,
  cwd repo root), and scripts/eval_lift.py --ckpt tmp/last.pt --n 2 --seed 1 --out tmp2 exits 0 and writes
  summary.md (allow up to 5 minutes).
