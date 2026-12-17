WHAT WE WILL BUILD
Two realism fixes to the synthetic tennis video before any method is judged on it. (1) Anti-aliasing: each pixel
shows the average over its area, as a real camera does. A distant ball (under one pixel wide) then shows as a faint
blob instead of vanishing, and thin distant lines stay continuous instead of breaking into dashes. (2) Rallies with
more net clearance (0.5–1.8 m instead of 0.35–0.95 m), so balls bounce higher and returns are struck near 1 m, as
in real groundstrokes.

HOW WE WILL TEST IT
Hidden tests check that a tiny ball leaves the right total amount of colour (its true area in pixels) wherever it
sits within a pixel and however fast it moves, that thin lines show their true width with no gaps, and that depth
everywhere, including image corners, is the distance along the camera axis. A test the last plan lacked: I planted
that bug and nothing caught it. Rally tests check the new contact heights and net clearances, and all 132 existing
tests must still pass.

WHY THIS TEST
The depth model (method A) and the ball tracker will be judged on these frames. If the ball vanishes in our render
but not in real video, method A would look worse than it really is, and the post would be unfair.

COMPUTE
CPU only, in the test container, minutes. Sent to the 3070 (no GPU used).
