# 2026-12-17 Method A (zero-shot monocular depth) result

Plan tennis-depth6, PR #6, swe-verify PASS @ 7988cb2. 20 rallies (seed 9000), realistic tracker noise, every 3rd frame, RTX 3070.

| Method | Median RMSE | p90 | Depth err at ball | s/frame |
|---|---|---|---|---|
| A DA2-Metric-Outdoor-L | 10.7 m | 15.9 m | 7.8 m | 0.095 |
| A+ DA2 (court-aligned) | 6.7 m | 10.7 m | 4.3 m | 0.095 |
| A Depth Pro | 20.6 m | 25.9 m | 18.9 m | 0.64 |
| A+ Depth Pro | 6.4 m | 10.3 m | 3.8 m | 0.64 |
| B physics | 0.087 m | 0.12 m | 0.06 m | 0.011 (CPU) |

Diagnosis: on 1442 frames where ball and background differ by >2 m in depth, raw network depth at the ball pixel
correlates with the background depth (0.64 DA2, 0.53 Depth Pro) more than with the ball (0.30, 0.17).
Decision: report A as is; caveat in the post that renders are flat-shaded and real footage may differ, but the
few-pixel ball is the same in real video. It took six sends (time limit, two broken hidden tests, Codex crash and
usage limit, border crash); lesson proposed as agent-board issue #28.
