Implement interface.md in tennis3d/physics_fit.py and scripts/run_clip.py, on top of the existing label_onsets.

Why: on a real clip the single-shot fit put far-side launches at the net (y=0.17 m) or behind the far baseline (y=16.3 m) with the
bounce on the hitter's side, so true shots failed the validity check. Constrain the launch (bounds in least_squares or a
reparameterisation, not a soft penalty that can lose) and seed from both court ends. Refactor the validity checks into segment_ok
and use it. Turn candidates come from the image track only; physics still decides. Keep fit_rally's behaviour unchanged for
existing callers, and keep every existing test passing, including tests/test_label_onsets.py and tests/test_run_clip.py.
