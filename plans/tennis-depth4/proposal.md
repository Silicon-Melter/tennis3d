WHAT WE WILL BUILD
Method A, the "just ask a depth AI" baseline. Run an off-the-shelf monocular depth network (Depth Anything V2 metric,
Apple Depth Pro) on each rendered frame, read the depth where the tracker says the ball is, and turn it into a 3D
point. We give it every fair advantage: a variant that rescales its depth to match the known court plane (A+), and
two ways of reading the depth at the ball. Then a script scores A, A+ and method B on the same 20 noisy rallies,
with the same tracker input and the same calibrated camera, against exact ground truth. It also saves example frames.

HOW WE WILL TEST IT
Hidden unit tests check the geometry with exact answers: back-projection, the court-plane depth map, the court mask,
the scale fit (recovering a known scale and offset, even with outliers), and the depth read-out at the ball. The
evaluation script is smoke-tested end to end on CPU with a fake depth model. The real run is a GPU step on the
3070's GPU 1 (about 1 hour), and its summary table is the result.

WHY THIS TEST
The post's central comparison is A against B. If the back-projection or the scale fit had a bug, A would look worse
than it is, and the comparison would be unfair. So every geometric piece is pinned to hand-computed values before
any network runs.

COMPUTE
Tests: CPU in the test container. Real evaluation: GPU 1 on the 3070, about 50 minutes (time limit 75 min; the first attempt, tennis-depth, was cut at the default 30-min limit after 13 of 20 rallies) (two models, 20 rallies, every
3rd frame). The first GPU step installs a Python environment with PyTorch and transformers (downloads about 3 GB).
