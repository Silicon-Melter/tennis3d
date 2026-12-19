WHAT WE WILL BUILD
A classical front end that turns a real video into our methods' inputs, and a script that runs B, C and H on OpenAI's own
GPT-6.3 Astra tennis demo clip (28 s, 1920×1080, 24 fps, fixed camera behind the near baseline, with audio):
- court keypoints refined from rough hand marks by snapping to the white lines, giving the camera calibration;
- the ball found by background subtraction plus a colour mask (the camera does not move);
- hit times from racket-sound onsets in the audio;
- outputs: 3D paths, bounces with signed distance to the nearest line (to check the disputed in/out call), an overlay video,
  and overhead and side views.

HOW WE WILL TEST IT
Hidden tests run on our own rendered video, where the truth is known:
- keypoint refinement within 2 px of the true projection from a ±15 px start;
- ball detection with a median error under 2 px and at least 80% of visible frames found;
- audio onsets within 10 ms of known clicks;
- the whole script from video to 3D: B's error against the truth under 0.3 m.
The real clip has no ground truth. The cmd step runs it, and the lead reviews the calibration residual, each shot's
reprojection error (does a physical flight fit at all?) and the overlay video.

WHY THIS TEST
- The rendered video checks every stage against the truth before we trust it on a clip with no truth.
- On the AI-generated clip, a high reprojection error is itself the finding: the footage would not be physically consistent.

COMPUTE
CPU only, minutes. The clip stays on the 3070 (~/tennis3d-data/astra/) and is never committed.
