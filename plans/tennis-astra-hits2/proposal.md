WHAT WE WILL BUILD
Hit detection from the ball's 2D track, so run_clip finds hits without the lead's manual step, and a test for the scenery mask.
On OpenAI's Astra clip, audio onsets (46 in 28 s) also catch bounce sounds. The lead's hand rule found the 17 real hits:
- reversals of the image-v direction;
- a far hit only high in the image and a near hit only low;
- of two same-side reversals in a row, the later one (the first is a bounce);
- snapped to an audio onset within 0.12 s.

HOW WE WILL TEST IT
Hidden tests on rendered rallies with known hit times, from a camera behind the baseline. The audio has clicks at both hits
and bounces. Every true hit must be found within 1 frame (or 10 ms with audio snapping), with no bounce reported as a hit.
The scenery test: a static yellow blob in the image must never be picked while the moving ball is visible.
The cmd step reruns the Astra clip with no --hits. Expect about the lead's 17 hits.

WHY THIS TEST
The rendered audio contains bounce clicks, the exact failure seen on the real clip. Hits must come from the track.

COMPUTE
CPU only, minutes.
