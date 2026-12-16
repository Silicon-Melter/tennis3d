Write tests for the tennis simulator described in interface.md (read it fully; it is the contract). The owner wants
exact, trustworthy 3D ground truth: every later accuracy number depends on it. Derive expected values independently
(by hand, closed form, or physics reasoning), never by calling the code under test to produce the expected value.

Cover, one test file per module (tests/test_court.py, test_physics.py, test_camera.py, test_rally.py,
test_observe.py, test_dataset.py, test_metrics.py):

Court
- 14 keypoints in the documented order and coordinates, all z = 0; 3 net-top points; net_height at x = 0, ±6.40, ±10.
- is_in on hand-placed bounces: centre of the far court; touching the singles sideline (x = 4.115 + 0.03) is in,
  x = 4.115 + 0.04 is out; y = 11.9 in, y = 11.95 out; the wrong side of the net is out; receiving_side = -1 mirrored.

Physics
- No air (drag_coeff = 0, magnus = False): positions match p0 + v0 t + ½ g t² to 1e-6 m at several times; the flight
  stops exactly at z = radius (to 1e-9), and the contact time matches the closed-form root to 1e-6 s.
- With drag, a ball launched the same way lands shorter, and its speed at the top is lower, than without drag.
- Magnus with the documented sign convention: topspin lands shorter than no spin, backspin longer, for the same launch.
  The acceleration with spin parallel to velocity has no Magnus part.
- bounce: vz_out = -0.75 vz_in exactly; friction = 0 leaves horizontal velocity and spin unchanged; a no-spin ball
  loses horizontal speed but never reverses; kinetic energy (translational + rotational, I = 2/5 m r²) never increases;
  with high friction a skidding ball leaves rolling (contact-point horizontal velocity ≈ 0).

Camera
- A look_at camera with a hand-computed case: e.g. eye (0, -20, 10), target (0, 0, 0): the target projects to the
  image centre; a point straight above the target projects above the centre (smaller v); a point at +x projects right.
- ray(project(X)) passes through X (distance < 1e-9) for random points in front; points behind give NaN.
- center() equals the eye; R is orthonormal with det +1.
- sample_broadcast_camera: over 50 seeds, every court keypoint and net-top point is inside the image with the 5% margin,
  and the eye lies in the documented box.

Rally
- Same seed gives identical arrays; different seeds differ. t[i] = i/fps exactly.
- Over 100 rallies: every bounce event has z = BALL_RADIUS within 1e-3 m; event times increase; events and
  shot_is_in agree with is_in applied to each first-bounce position; every shot's ball centre clears the net by at
  least BALL_RADIUS + 0.05 at its crossing; all values finite; per-sample speed below 75 m/s.
- Out rate of final shots over 400 rallies is within 0.1 ± 0.05; non-final shots are always in.

Observe
- With all noise 0: uv equals cam.project(xyz) on in-image frames, conf = 1, no false positives.
- dropout = 0.3 on long sequences gives a missing fraction of 0.3 ± 0.05 (visible frames only); missing frames are NaN
  with conf 0. pix_sigma = 2 gives a residual std of 2 ± 0.2 px. false_pos_rate behaves likewise and flags them.
- Same rng seed gives an identical Observation.

Dataset
- save_rally then load_rally gives exactly the documented keys and equal values (event_kind as strings).
- make_dataset writes n files named rally_00000.npz… and is deterministic for a seed.

Metrics
- rmse_3d: zero on identical; a constant 0.1 m offset gives 0.1; NaN frames excluded; all NaN gives NaN. coverage.
- match_bounces on a hand case with one match, one miss beyond max_dist, one spurious.
- net_crossings on a straight line crossing y = 0 at x = 0, z = 1.5 gives clearance 1.5 - 0.914 at the interpolated time.
- summarize on identical prediction gives zero errors.

Keep tests fast (whole suite well under 60 s). Use only numpy, scipy and pytest.
