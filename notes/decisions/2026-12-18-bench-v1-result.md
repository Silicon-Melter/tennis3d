# 2026-12-18 Benchmark v1: B vs C vs hybrid H (C→B)

Plan tennis-bench2, merged as PR #8 (swe-verify PASS @ b094e83). Results: 3070:~/tennis3d-results/bench-v1/.
30 rallies (seed 11000), C = 40k checkpoint (lift-v2). Median / max RMSE (m):

| Condition | B | C | H | H guided |
|---|---|---|---|---|
| realistic | 0.067 / 0.461 | 0.182 / 0.333 | 0.064 / 0.126 | 121/123 |
| pix0 | 0.033 / 0.081 | 0.196 / 0.311 | 0.033 / 0.115 | 120/123 |
| pix2 | 0.116 / 1.524 | 0.195 / 0.338 | 0.112 / 0.307 | 111/123 |
| pix4 | 0.281 / 2.688 | 0.227 / 0.359 | = B | 0/123 |
| drop0 | 0.058 / 0.170 | 0.210 / 0.305 | 0.057 / 0.168 | 122/123 |
| drop30 | 0.069 / 0.671 | 0.251 / 0.351 | 0.068 / 0.151 | 122/123 |

Calls (153 first bounces): B 151, H 152, C 92 at realistic noise.
Close calls (within 25 cm of a line, n=7): B and H 7/7, C 0/7.
H is about 2× faster than B (3.9 s vs 7.5 s on a shared CPU) and cuts B's tail.
At 4 px, C has a lower median than B.

Follow-up (lead's spec flaw): the guided acceptance threshold is a fixed 3 px rms, so H never uses the guess at 4 px noise.
Make it scale with the measured track noise. Do this together with the bench rerun on the 120k checkpoint (tennis-bench3),
sent only after tennis-lift-long finishes: last.pt is written every 2000 steps, so an early bench would silently use a partial model.
