WHAT WE WILL BUILD
A renderer that turns a simulated rally into a broadcast-style video (court, lines, net, two simple players, a
motion-blurred ball) plus an exact depth map for every frame. The depth-model method (A) needs real-looking frames,
the learned method (C) and the ball tracker need video, and the depth maps let us check a depth model pixel by
pixel. Also a fix to the simulator: return shots are struck at a realistic height (0.6–1.3 m), not 0.45 m.

HOW WE WILL TEST IT
Hidden tests check the picture against geometry worked out independently: court lines appear exactly where the
camera projects them, the depth at a ground or net pixel equals that point's distance from the camera, the ball is a
disc of the right size and colour at its projected centre, a moving ball is smeared along its direction of travel,
the net hides what is behind it, the sky has no depth, and the video file has one frame per rally sample.
Separate tests check the new contact heights, and every simulator test from the last plan must still pass.

WHY THIS TEST
If a line is drawn 10 cm off, or depth is measured along the ray instead of the camera axis, the depth-model
baseline would be judged wrongly and the post's numbers would be unfair. So each rendered pixel is pinned to a
value computed from the camera, not taken from the renderer.

COMPUTE
CPU only, in the test container. Minutes. Sent to the 3070 (no GPU used).
