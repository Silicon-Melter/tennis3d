WHAT WE WILL BUILD
A labeller that decides which audio onsets are racket hits and which are bounces (or noise), by physics.
The track rule (lowest image point = near hit) failed twice: on the near side that point is often the bounce.
New rule: hits are a subset of the onsets. A segment between two consecutive hits must be ONE shot: one flight
that crosses the net once, with at most one bounce, fitted by B's physics. A dynamic program over the onsets
picks the subset with the lowest total reprojection cost plus a small per-hit penalty.
run_clip uses it by default; --hits and --audio-hits keep the old paths.

HOW WE WILL TEST IT
Hidden tests on simulated rallies seen from a broadcast camera, with onsets = true hits + true bounces + a few
random noise onsets, all jittered. Every true hit after the serve must be labelled a hit within 10 ms, no bounce
or noise onset may be labelled a hit. Plus small cases (two shots by hand) and a rendered end-to-end clip.
The cmd step reruns OpenAI's clip with no --hits and lists the labelled hits next to the lead's 17 hand hits.

WHY THIS TEST
Bounce sounds among the onsets are exactly what broke the real clip, and near-side bounces are what broke the
last rule; the simulated rallies contain both, with known truth.

COMPUTE
CPU only. About 150-300 short shot fits per clip, minutes.
