Implement interface.md: tennis3d/demo.py and scripts/demo_video.py. OpenCV drawing only (no matplotlib), fast enough for a 28 s
1080p clip in a few minutes on 4 cores: precompute per-frame data once, decode the source once, stream frames out.
Look: dark navy panels (#0f1a2b-ish), thin white court lines, yellow ball, height-coloured trail, legible text (cv2 Hershey,
antialiased), panel titles "Source clip + our 3D, reprojected", "Our 3D reconstruction", "Bounces (overhead)". Keep numbers rounded
(speed to 1 km/h, clearance to 1 cm, margin to 0.1 cm). Do not change other modules.
