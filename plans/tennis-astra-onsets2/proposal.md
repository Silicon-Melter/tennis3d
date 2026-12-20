WHAT WE WILL BUILD
A fix for the hit labeller from tennis-astra-onsets (its code is this plan's base). On OpenAI's clip it labelled
7 of 17 hits right: each shot was fitted on its own, the fit started the ball at impossible places (at the net,
or behind the far baseline with its bounce on the hitter's side), so true shots failed the net check.
1. Launch prior: a shot must start where a player can hit from: at least 6 m from the net, 0.3-3 m high.
   Fits start from seeds there, on both ends of the court.
2. Silent hits: a hit whose sound is missing may be placed at a turn in the ball's image track, at a higher cost.
3. A direct test of the bounce-side check, which no test covered.

HOW WE WILL TEST IT
Hidden tests on simulated rallies from a high camera behind the baseline, like OpenAI's: the fitted launch of
far-side shots is within 1 m of the truth; all hits found, no bounces; with one hit's sound removed it is still
found (within 0.1 s). The cmd step reruns the clip; the lead compares to the ball track by eye.

WHY THIS TEST
It reproduces both failures seen on the real clip: wrong far-court launches and missing hit sounds.

COMPUTE
CPU only, about 1-2 h.
