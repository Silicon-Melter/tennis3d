Implement interface.md: `label_onsets` in tennis3d/physics_fit.py and its use in scripts/run_clip.py.

Reuse the existing single-shot fitting machinery (the same code fit_rally uses per shot), so a segment's fit equals a one-shot
fit_rally on that window. Cache segment fits. The net-crossing and bounce-side checks are what separate a hit from a bounce:
a near bounce followed by the near player's hit gives a "segment" that never crosses the net. Pick hit_penalty from the noise
estimate so that splitting a true shot in two always costs more than it saves; document the choice in the docstring.
Keep every existing test passing (tests/test_run_clip.py uses the default hit source).
