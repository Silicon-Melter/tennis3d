# 2026-12-19 Run our methods on OpenAI's own Astra tennis clip

- The owner supplied the demo clip (downloaded from X): 28.1 s, 1920×1080, 24 fps, AAC audio, sha256 e5ad8631...
- Stored on the 3070 at ~/tennis3d-data/astra/ (clip.mp4, clip.wav, and rough_kp.json with the lead's rough hand marks).
  Never committed: the clip is OpenAI's content.
- Camera fixed, elevated behind the near baseline; all 14 court keypoints, the net and the ball are visible.
- C was trained only at 50 fps and the clip is 24 fps, so this is an out-of-distribution test for C. B and H work at any fps.
- No ground truth (the clip is AI-generated). The reviewed evidence is the calibration residual, each shot's reprojection rms
  (is any physical flight consistent?), and the bounce line margins (the disputed in/out call).
- Plan tennis-astra: classical front end (line-snapped keypoints, background subtraction plus colour ball detection, audio
  onsets), tested on rendered video with known truth, then a cmd step on the clip.
- Visualisation of the synthetic benchmark: artifact "Tennis 3D reconstruction" (https://claude.ai/artifact/Sap14iApGQhRb5UMipzCTm).
