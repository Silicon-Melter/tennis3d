# Interface: tennis-astra-hits

Builds on `tennis3d/video_front.py` and `scripts/run_clip.py` (PR #10). Read them first.

## `video_front.track_hits(uv (N,2), fps, img_size, court_kp_uv (14,2), *, audio_onsets=None, snap_s=0.12, min_gap_s=0.6) -> list of (time_s, side)`
- side is "near" or "far": which player hit it. The camera is behind the near (−y) baseline, as in broadcast and in sample_broadcast_camera.
- Smooth the track's v (image row) over a few frames, ignoring NaN.
- A direction run is at least 4 frames of consistent sign of dv.
- A reversal from v increasing to v decreasing is a near-player candidate; from v decreasing to v increasing, a far-player candidate.
- Keep a near candidate only if its extreme v is below the image row of the near service line, i.e. closer to the camera. That row
  is the mean v of court keypoints 10, 11 and 13, minus 10%.
- Keep a far candidate only if its extreme v is above the image row of the far baseline plus 30% of the far baseline-to-net gap,
  i.e. near or behind the far baseline. Take the net row from the court keypoints' homography at y = 0.
- Of consecutive kept candidates on the same side, keep the later one (the earlier was a bounce kink).
- Time = the frame of the extreme v / fps. Snap it to the nearest audio onset within snap_s, if any.
- Enforce min_gap_s.

## `scripts/run_clip.py`
- Default hit source = `track_hits` with the audio onsets for snapping. `--hits` still overrides. `--audio-hits` keeps the old audio-only behaviour.
- Print each hit's time, side and source (track, track+audio, manual).
