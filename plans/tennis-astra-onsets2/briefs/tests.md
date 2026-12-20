Write tests for interface.md in tests/test_label_onsets2.py. Do not edit tests/test_label_onsets.py. Read tennis3d/physics_fit.py,
sim.py, rally.py, camera.py and the existing tests/test_label_onsets.py first. CPU only. Expected values from your own construction
(simulator truth), never from the code under test.

Camera "high broadcast", like the real clip: Camera.look_at(eye=[0.5, -11.885-8, 10], target=[0, 2, 0], ...) at 960x540, focal
so both baselines are in view (check that all 14 court keypoints project inside the image). Also one sample_broadcast_camera seed.

- fit_segment on single simulated shots from the FAR side (hitter at y ≈ +11..+13 m) and the near side, 3 seeds each, 1 px noise,
  fps 25 and 50: launch within 1.0 m of the true launch point; |launch y| >= 6; contacts[0] within 0.5 m of the true bounce.
- fit_segment on a window with < 6 detections -> None.
- segment_ok on hand-built paths: a straight far-to-near path with its bounce on the near side -> True; the same path with its
  bounce on the far (hitter's) side -> False; a path that never crosses y=0 -> False (and True with final=True if it moves toward
  the net); a path crossing twice -> False.
- label_onsets on simulated rallies (3 seeds, n_shots (4, 6), high camera): onsets = hits + bounces + 2 noise times, 3 ms jitter:
  all hits after the first returned within 10 ms, no bounce or noise onset returned.
- Same with ONE middle hit's onset removed: that hit is still returned within 0.1 s (as a turn), the rest as above.
- extra_candidates=False with a removed onset: the removed hit is not returned (the old behaviour).
Keep the file under 15 minutes on 4 cores.
