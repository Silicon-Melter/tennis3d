# linkedin-slop

What this repository is: <one line>.
Test command: `<command, e.g. python3 -m pytest -q>`.

## How work is done here
- The owner talks to one lead session. The lead does not edit code: it writes a plan under `plans/<plan>/`, sends it to a
  worker machine with `board-plan`, reviews the result and writes the owner's report. The `board-plan` skill has the steps.
- The test command and the test container are in `board-plan.json`; plans do not repeat them.
- Decisions, results and where the project stands go in `notes/`, committed with the work:
  `notes/HUB.md` (where things stand), `notes/decisions/` (one dated file per decision), `notes/roadmap.json` (the steps
  the board's Projects tab shows).

## Rules of this project
- <anything every agent must know: data that must not leave the machine, files that must not change, naming>
