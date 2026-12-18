# tennis-bench3: noise-scaled hybrid acceptance and the final benchmark (120k C)

## WHAT YOU ASKED FOR
Fix the lead's 3 px acceptance limit, which kept the hybrid from ever using C's guess at 4 px noise, and rerun the benchmark with the 120k-step C.

## WHAT WAS BUILT
- `physics_fit.pixel_noise(uv, fps)`: the centre residual of a 7-frame quadratic fit, a robust MAD, and a leverage correction.
- A guided shot is accepted when its rms is at most max(3, 1.5 σ̂).
- The bench rerun on lift-v3.

## HOW IT WAS TESTED, AND WHY THAT WAY
- 10 hidden tests: the noise estimate within 25% of a known σ (0.5–4 px), robust to false positives and gaps; a perfect guess
  accepted at 4 px; a garbage guess no worse than B.
- The lead's swe-verify (PASS @ ba20593): 258 passed on the Pi, and 3 of 4 mutations caught. The lead also checked the
  estimator's weights by hand.

## TEST DESIGN
The noise estimate is tested against a known σ, apart from the threshold. The 4 px pair tests both sides of the acceptance limit.

## RESULT
Final table. 30 unseen rallies (seed 11000), median / max 3D RMSE in m, in/out calls out of 153, close calls out of 7:

| Condition | B physics | C learned (120k) | H hybrid C→B |
|---|---|---|---|
| realistic (1 px, 10% drop) | 0.067 / 0.461, 151, 7/7, 4.2 s | 0.121 / 0.259, 120, 0/7, 0.03 s | **0.064 / 0.126, 152, 7/7, 2.3 s** |
| 0 px | **0.033 / 0.081** | 0.122 / 0.220 | 0.033 / 0.082 |
| 2 px | 0.116 / 1.524, 148 | 0.131 / 0.260, 121 | **0.113 / 0.307, 150** |
| 4 px | 0.281 / 2.688, 145, 5/7 | **0.161 / 0.297**, 118, 0/7 | 0.273 / 0.992, 145, 5/7 |
| dropout 0 | 0.058 / 0.170 | 0.120 / 0.203 | **0.057 / 0.168**, 2.2 s vs 4.2 s |
| dropout 30% | 0.069 / 0.671 | 0.157 / 0.266 | **0.068 / 0.148** |

- H is the best or equal in every condition except 4 px, where C has the lowest typical error.
- H is 1.8× faster than B and removes B's bad tail.
- C gets no close calls right in any condition.
- At 4 px, H used the guess on 32 of 123 shots (was 0) and cut B's worst rally from 2.69 m to 0.99 m.

## WHAT THIS DOES NOT PROVE
- Synthetic rallies only.
- The rms gate's rejecting side has no test: mutating the limit to infinity passes every test, because earlier checks
  reject garbage guesses first.
- 1.5 σ̂ is tight against the 2D rms (≈ 1.41 σ for pure noise). A larger factor would guide more shots at 4 px, but it is untested.

## WHAT YOU NEED TO DO
Nothing. The lead merges.
