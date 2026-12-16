WHAT WE WILL BUILD
A tennis simulator that gives exact 3D ground truth. It covers ball flight (gravity, air drag, spin), bounces, whole
rallies between two players (about 10% of final shots land out), a broadcast-style camera behind the near baseline,
and the noisy 2D ball positions a tracker would see (pixel noise, missed frames, false detections, jittered hit times
standing in for audio). It saves each rally as one file, and it has the scoring functions every later method is judged
by: 3D error, bounce-position error, in/out calls, net clearance. No video rendering yet; that is the next plan.

HOW WE WILL TEST IT
Hidden tests check the physics against closed-form answers (no air: the exact parabola), the bounce rule (vertical
speed times 0.75, no change without friction, never gains energy), the camera against hand-computed projections and
round trips, line calls on hand-placed bounces, that every simulated shot clears the net and lands where its label
says, that the noise settings do what they say, that a file saved and loaded comes back the same, and the metrics on
cases worked out by hand.

WHY THIS TEST
Every later number in the LinkedIn post (and the learned model's training data) comes from this simulator. A sign
error in spin, a bounce that gains energy, or a camera that projects mirrored would silently corrupt all of them, so
each piece is pinned to an answer computed independently of the code.

COMPUTE
CPU only, in the test container. Minutes. Sent to 4090-u24, no GPU used.
