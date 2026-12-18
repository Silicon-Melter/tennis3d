# 2026-12-19 Final benchmark (bench-v2): B vs C (120k) vs hybrid H

Plan tennis-bench3, merged as PR #9 (swe-verify PASS @ ba20593). Results: 3070:~/tennis3d-results/bench-v2/.
30 rallies (seed 11000). Median / max RMSE (m):

| Condition | B | C 120k | H |
|---|---|---|---|
| realistic | 0.067 / 0.461 | 0.121 / 0.259 | 0.064 / 0.126 |
| pix0 | 0.033 / 0.081 | 0.122 / 0.220 | 0.033 / 0.082 |
| pix2 | 0.116 / 1.524 | 0.131 / 0.260 | 0.113 / 0.307 |
| pix4 | 0.281 / 2.688 | 0.161 / 0.297 | 0.273 / 0.992 |
| drop0 | 0.058 / 0.170 | 0.120 / 0.203 | 0.057 / 0.168 |
| drop30 | 0.069 / 0.671 | 0.157 / 0.266 | 0.068 / 0.148 |

At realistic noise:
- Calls out of 153: B 151, C 120, H 152.
- Close calls out of 7: B 7, C 0, H 7.
- Seconds per rally: B 4.2, H 2.3, C 0.03.
- Method A (depth networks, tennis-depth6, 20 other rallies): A+ median 6.4–6.7 m.

Known gaps:
- The rms gate's rejecting side is untested.
- A guided-acceptance factor of 1.5 σ̂ is tight against the 2D rms (≈ √2 σ), so only 32/123 shots are guided at 4 px.

Next: P5b, the demo video plus the post draft from this table. The real-clip front end is optional.
