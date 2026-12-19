Implement interface.md: `track_hits` in tennis3d/video_front.py and its use in scripts/run_clip.py.

The lead's hand version, which works on the real Astra clip, is described in proposal.md: follow it. Thresholds come from the court
keypoints, so they adapt to the camera. If the scenery test fails, fix the scenery mask so it handles a single static blob over a
short clip. Keep every existing test passing.
