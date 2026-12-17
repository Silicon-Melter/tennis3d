WHAT WE WILL BUILD
Method B, the "classical" answer to the Astra tennis demo. (1) Calibrate the camera from the 14 court-line corners
(and the net top): where it stands, where it points, how zoomed in. (2) For each shot between two racket hits (hit
times come from audio), find the launch position, velocity and spin whose simulated flight, bounce included, best
matches the 2D ball track seen by the camera. Physics fixes the depth that one camera cannot see: gravity sets the
scale, and the bounce happens on the known ground plane. The output is the ball's 3D position in every frame, the
bounce spots and the in/out calls.

HOW WE WILL TEST IT
Hidden tests use the simulator's exact ground truth. With perfect 2D input the method must recover the 3D path to
within 2 cm. With realistic tracker noise (1 px jitter, 10% missed frames, 2% false detections, 5 ms audio timing
error) the median 3D error over 20 rallies must stay under 25 cm, with in/out calls at least 85% right. With 30%
missed frames it must still work (under 40 cm). Calibration must recover the exact camera from perfect keypoints and
stay close with 1 px keypoint noise.

WHY THIS TEST
These are the numbers the post will quote against Astra, so they must come from known truth, not from how the output
looks. The noise-free case proves the method is right; the noisy cases show how it holds up.

COMPUTE
CPU only, in the test container, minutes. Sent to the 3070 (no GPU used).
