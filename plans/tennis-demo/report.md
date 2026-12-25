WHAT YOU ASKED FOR
A demo clip showing the ball in 3D next to OpenAI's Astra tennis clip.

WHAT WAS BUILT
tennis3d/demo.py and scripts/demo_video.py: a 1920x1080 video with OpenAI's clip on the left (our 3D path, ball and bounce
rings drawn back onto it), an orbiting 3D view on the right, an overhead bounce map, and a panel with each shot's speed, net
clearance and call. Optional title, slow-motion window with a 3x zoom on the bounce, and the clip's audio via ffmpeg.
Bounce rings and calls use the physics fit's exact bounce; a bounce with no detection within 0.25 s shows "no call".

HOW IT WAS TESTED, AND WHY THAT WAY
14 hidden tests from a separate writer on simulated rallies with known 3D truth: speed, net clearance, in/out margins,
drawing positions (within 2-3 px of the projected truth), panel layout, frame counts with and without slow motion.
The lead rendered the real clip (astra-v8 results, frames 0-630) and checked the frames by eye at the start, mid rally,
the close call and the end. Two rounds were sent back after that check: (1) every bounce was drawn, including second bounces
and a fake one, and drawings spilled across panels; (2) the call came from the nearest video frame (0.3 cm) instead of the fit.

TEST DESIGN
- Wrong numbers on screen: shot_stats tests against hand-built paths; the speed mutant (x2) must fail them.
- Wrong colours for in/out: draw_bounces colour test; the colour-swap mutant must fail it.
- Ball drawn in the wrong place: compose_frame and draw tests against projected truth.
- Video length or size wrong: end-to-end subprocess tests on a rendered 2-3 s clip.

RESULT
All 16 tests pass on the coder's commit (try 4). swe-verify PASS @ 12e4913 (coder commit + hidden tests): full suite 281 passed on the 3070; speed, colour and margin mutants each fail a test.
Real clip: 630 frames (681 with slow motion), close call "IN by 1.3 cm", the runtime line reads
"Hybrid (H): 46 s on CPU for 26 s of video".

WHAT THIS DOES NOT PROVE
- No test checks that the fitted bounce is preferred over the frame-sampled one; that was checked by eye on the real clip only.
- The close-call margin itself moves 1-7 cm between runs on this clip (see notes/decisions/2026-12-19-astra-clip.md); the
  video shows one run (1.3 cm). "In" holds in every run.
- The hit times on the clip were picked by hand and checked against frames.

WHAT YOU NEED TO DO
Nothing to merge (the lead merges). Watch the video and say what to change before the post.
