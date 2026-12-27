# linkedin-slop

What this repository is: tennis3d, 3D tennis ball paths from one camera (classical CV + physics vs depth nets vs learned lifting), with a synthetic benchmark; public name github.com/Silicon-Melter/tennis3d.
Test command: `python3 -m pytest -q` (container in board-plan.json).

## How work is done here
- The owner talks to one lead session. The lead does not edit code: it writes a plan under `plans/<plan>/`, sends it to a
  worker machine with `board-plan`, reviews the result and writes the owner's report. The `board-plan` skill has the steps.
- The test command and the test container are in `board-plan.json`; plans do not repeat them.
- Decisions, results and where the project stands go in `notes/`, committed with the work:
  `notes/HUB.md` (where things stand), `notes/decisions/` (one dated file per decision), `notes/roadmap.json` (the steps
  the board's Projects tab shows).

## Rules of this project
- OpenAI's Astra clip, and any frame or video made from it, is never committed (it stays on the 3070 in ~/tennis3d-data/astra/).
- docs/index.md is the public write-up (GitHub Pages) and posts/linkedin.md the LinkedIn post; numbers in them must match notes/decisions/.
