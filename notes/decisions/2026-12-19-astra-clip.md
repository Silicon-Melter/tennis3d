# 2026-12-19 Run our methods on OpenAI's own Astra tennis clip

- The owner supplied the demo clip (downloaded from X): 28.1 s, 1920×1080, 24 fps, AAC audio, sha256 e5ad8631...
- Stored on the 3070 at ~/tennis3d-data/astra/ (clip.mp4, clip.wav, and rough_kp.json with the lead's rough hand marks).
  Never committed: the clip is OpenAI's content.
- Camera fixed, elevated behind the near baseline; all 14 court keypoints, the net and the ball are visible.
- C was trained only at 50 fps and the clip is 24 fps, so this is an out-of-distribution test for C. B and H work at any fps.
- No ground truth (the clip is AI-generated). The reviewed evidence is the calibration residual, each shot's reprojection rms
  (is any physical flight consistent?), and the bounce line margins (the disputed in/out call).
- Plan tennis-astra: classical front end (line-snapped keypoints, background subtraction plus colour ball detection, audio
  onsets), tested on rendered video with known truth, then a cmd step on the clip.
- Visualisation of the synthetic benchmark: artifact "Tennis 3D reconstruction" (https://claude.ai/artifact/Sap14iApGQhRb5UMipzCTm).

## First results (2026-12-19 16:40, lead runs on the 3070 with coder try 7 of tennis-astra)
- Calibration from the court lines: 0.46 px reprojection error. Ball detected in 91% of frames (after the scenery mask and region of interest).
- Audio onsets (46 in 28 s) catch the bounce sounds as well as the hits, so they are unusable as hit times. The coder did not implement
  hits from the track. The lead derived 17 hits from track reversals by hand (far hits at v < 230 px, near hits at v > 560 px; of two
  same-side reversals, the later one is the hit), snapped to audio onsets within 0.12 s:
  2.741, 4.374, 5.713, 7.167, 8.617, 9.989, 11.585, 12.813, 14.347, 15.464, 16.949, 18.131, 19.878, 21.105, 22.662, 23.989, 26.311.
  The serve and return in the first 2.7 s are left out.
- With these hits (results 3070:~/tennis3d-results/astra-v3):
  - H shot rms 1.8–3.7 px on all 17 shots: **a physical flight (gravity, drag, spin, bounce) fits the generated footage**.
  - 16 complete shots, all first bounces in, alternating sides. The last shot is cut off by the end of the clip, and its fit is junk.
  - C: 39–777 px rms. It does not transfer (24 fps against 50 fps in training, plus another camera).
- **Close call:** the near player's shot at 23.99 s bounces at x = 4.05–4.08 m (singles sideline 4.115 m) at about 24.8 s, so **in by 3–7 cm**
  (B +0.031 m, H +0.066 m). Frame 595 shows the ball on the right singles sideline (touching = in). It may be the call the critic
  disputed in Astra's overhead view; not yet checked against Astra's own output.

## Merged (PR #10, swe-verify PASS @ f66c771 on x86) and follow-up
- On ARM (lead-pi) one end-to-end test fails: B 0.70 m against 0.25 m on x86, with identical calibration. B picks a worse minimum on the cut-off last
  shot; this is the same platform sensitivity as rally 11002. Open item for physics_fit.
- The scenery mask has no test. Hits from the track are not in the code yet: plan tennis-astra-hits (sent 2026-12-19).
- The artifact "Tennis 3D reconstruction" now has the Astra-clip section (overhead path, close call, overlay still).

## Hit detection from the track: stopped after two failures (2026-12-19 18:40)
- tennis-astra-hits (Codex usage limit) and tennis-astra-hits2 (Sonnet coder, 3 tries) both failed. The hidden tests show the lead's rule
  is wrong: detected hits sit 0.27–0.30 s from the true hits. Cause: for the near player, the lowest image point of the ball is
  the BOUNCE, not the hit (after the bounce the ball rises, so it moves up the image, and keeps moving up after the hit). On the
  real clip, snapping to audio onsets within 0.12 s hid this. The 17 hand hits may therefore contain near-side bounce times;
  re-check before publishing.
- Better design, proposed to the owner: let physics label the audio onsets. Every onset is a hit or a bounce. Choose the subset of
  hits (dynamic programming over onsets, segments of up to 3 onsets) that minimises B's reprojection cost, with a bounce allowed
  inside each shot. "Physics decides which sounds are hits."

## 2026-12-20: close call re-checked; physics-labelled onsets sent
- Frames 570–581 checked by eye: the near player's forehand contact is at frames 574–575 (23.92–23.96 s); the hand hit
  23.989 s is within 2 frames. The close call (in by 3–7 cm at about 24.8 s) stands. The other 16 hand hits are not checked
  frame by frame.
- Owner said go: plan `tennis-astra-onsets` sent to the 3070. Hits are a subset of the audio onsets, chosen by a dynamic
  program over single-shot physics fits; a segment must cross the net once with its bounce on the receiver's side.
  Results go to ~/tennis3d-results/astra-v5.

## 2026-12-20: tennis-astra-onsets result: passes its tests, wrong on the real clip; held at review
- Hidden tests (8, simulated rallies with bounce and noise onsets): pass on coder try 3 (codex). swe-verify running on the 3070.
- Astra clip (astra-v5): 12 hits labelled vs the 17 hand hits; 7 agree. Nothing before 9.989 s is labelled, and
  12.31 / 16.49 / 18.487 / 19.501 are picked instead of 12.813 / 16.949 / 18.131 / 19.878.
- Track 11.4–14.5 s: far hit ~11.55, near BOUNCE ~12.26–12.38 (v 695 then 680), near hit ~12.8, far hit ~14.3.
  So 12.31 is the bounce: the hand hit 12.813 is right and the labeller is wrong.
- Cause: the single-shot fit falls into wrong minima on this clip (16.949→18.131 launches at y=0.17 m, at the net;
  11.585→12.813 launches at y=16.3 m with its bounce on the hitter's side). True segments then fail the net-crossing
  check, and a wrong chain of valid segments wins. Missing onsets (5.713 and 26.311 have none) break the chain too.
- Third attempt at automatic hits. Stopped to ask the owner. Next idea: a physical launch prior (hitter |y| >= 6 m,
  height 0.3–3 m) with seeds there, and allowing a hit without an onset at a cost.

## 2026-12-20: owner chose option 1: tennis-astra-onsets2 sent
- swe-verify of the onsets coder commit (+ hidden tests) on the 3070: 280 passed. Mutants: no net-crossing check caught
  (2 failed), no hit penalty caught (1 failed), no bounce-side check NOT caught. tennis-astra-onsets aborted; its code is
  branch base/tennis-onsets, the base of tennis-astra-onsets2.
- tennis-astra-onsets2: launch prior (|y| >= 6 m, z 0.3–3 m, bounded, seeds at both ends), silent hits at image-track
  turns (3x penalty), public segment_ok with direct tests, high-camera simulated tests. Clip rerun to astra-v6.

## 2026-12-20: tennis-astra-onsets2: tests pass (32), real clip worse (2 hits); stopped, owner asked
- astra-v6 labelled only 26.644 (onset) and 27.771 (turn). The DP keeps only the earliest start with an UNBROKEN valid
  chain to the clip end, so one bad segment discards everything before it.
- fit_segment on the 16 hand-hit pairs: 13 valid. Invalid: 9.989→11.585, 18.131→19.878, 23.989→26.311, each with a second
  contact near the receiver's baseline (ball low at the end of the window).
- 9 of 16 fitted launches sit on a bound: far shots at y = 6.0 m (true hitter ~12 m), near shots at y = −18…−20 m or z = 3.0.
  The clip's ball motion does not fit our ball physics well when each shot is fitted alone (AI-generated video, or a depth
  scale error in the calibration). The context-linked fit_rally with hand hits gave 1.8–3.7 px and plausible bounces.
- Fourth attempt at automatic hits. Not merged; branch base/tennis-onsets and the onsets2 coder commit are kept.

## 2026-12-20: owner chose A: hand hits frame-checked; astra-v7 is the clip result of record
- All 17 hand hits checked against the ball track (image row ±8 frames) and, where in doubt, the frames. 16 hold.
  18.131 was 3 frames early: 17.92 s is the near bounce, the near player's contact is about frame 438 → 18.27 s.
- astra-v7 (master e712e3b, board-job astra-clip-v7, hits as above with 18.27): calibration 0.46 px; B shot rms 1.0–4.0 px,
  H 1.8–3.7 px. H: the first bounce of all 16 complete shots is in, sides alternate. B shot 8 (14.35 s) kept only 6 points and put its
  bounce at y = 1.16 m; H fixes it (25 points, bounce in). The last shot (26.31 s) is cut off; its fitted bounce is meaningless.
- Close call unchanged: shot at 23.99 s lands x = 4.084 (B) / 4.049 (H) against the singles line 4.115 → in by 3.1 / 6.6 cm.
- Limit: hit times are hand-picked (checked). Far hits are judged to ±2 frames; fit_rally holds the launch to ±30 ms.
- tennis-astra-onsets2 aborted; its code kept on branch wip/onsets2 (and base/tennis-onsets). Artifact updated to v7.

## 2026-12-25: the 26.311 "hit" is after the point; close-call margin is only good to a few cm
- Demo frames at 27.6 s show the point is over (crowd clapping, far player picking the ball up): 26.311 is not a rally shot.
- astra-v8: --frames 0:630 (to 26.27 s), the 16 frame-checked hits without 26.311. H shot rms 1.8–4.0 px. Close call (shot at
  23.97 s): x = 4.101 (B) / 4.102 (H) → in by 1.4 / 1.3 cm. Earlier runs on the same clip: 3.1 / 6.6 cm (v7), 8.4 cm (v5).
- So: IN in every run, but the margin moves 1–7 cm with small changes in the window. At the far sideline 1 px ≈ 1–2 cm and that
  shot's rms is ~4 px. The post must say "in by a few cm", not a precise number. v8 is the run of record for the demo.

## 2026-12-25: demo video merged (#11)
- tennis3d/demo.py + scripts/demo_video.py; swe-verify PASS @ 12e4913 (281 passed; speed/colour/margin mutants caught).
- Renders on the 3070 at ~/tennis3d-results/demo-v3/ (demo.mp4 with 1/4-speed zoom on the close call, demo-audio.mp4 with
  sound), from astra-v8, frames 0:630. Not in the repo (OpenAI's frames).
- Gap: no test that the fitted bounce is preferred over the frame-sampled one (checked by eye).

## 2026-12-27: Astra's published result compared; site page with OpenAI's clip side by side
- OpenAI's launch page (https://openai.com/index/introducing-gpt-6-3-astra/) ships the widget data in its JS chunk: Astra's 2D ball
  track (674 frames, 1920×1080 px), hit frames A (17) and bounce frames B (21), audio events (18 hits incl. the serve 1.337 s and
  25.543 s after the point; crowd reaction from 24.853 s). The 3D is computed in the browser: fixed perspective (far baseline
  850 px, near 1920 px), ball height 1 m at hits (2.65 m at the serve), 0 at bounces, depth interpolated linearly. No physics.
- Recomputed with the page's formula and compared with astra-v8 H: 16 first bounces, median 0.36 m apart, worst 2.87 m (shot 11),
  mostly along the court. Shot 16 (close call): Astra x = 4.211 → OUT by 9.6 cm (ball centre), ours 4.102 → IN by 1.3 cm.
  The only first bounce Astra's published view puts out, so most likely the one the critic meant.
- Hit times: our hand hits match Astra's audio hits within 5 ms on 14 of 16; 5.713 vs 5.849 and 18.27 vs 18.304 differ.
- Evidence for IN (no ground truth): physics fit at 4 px rms, the frames show the ball on the line, crowd reaction starts at the bounce.
- Owner asked to show OpenAI's clip side by side on the personal site: done (noppawit-earth.github.io PRs #19–#21,
  /projects/tennis3d/). OpenAI's frames are on the site only, still not in this repo.

## 2026-12-27: 3D side-by-side video; our launch points on the clip are wrong
- docs/media/astra-vs-ours-3d.mp4/.gif: Astra's published path vs astra-v8 H, same camera, plus a side view. No OpenAI frames.
  Render script and inputs: 3070 ~/tennis3d-results/compare3d/.
- Version with OpenAI's footage (site only, not in this repo): footage-vs-3d.mp4, same folder on the 3070.
- Player positions checked in the clip at all 16 hits: always on or just behind a baseline.
- Found while making it: H's first sample after a hit is at |y| = 2.3–6.3 m for the 7 far shots 1,3,5,7,9,13,15; 19–22 m for near
  shots 4,6,8,10,12 (and far shot 11); 5.2 m for shot 16. Only shots 2 and 14 start near the baseline. Jumps at the 15 joins:
  median 7.6 m, range 1.2–15.1 m. B is similar. So on this clip launch depth, speed and net clearance are not reliable; the bounces
  (z = 0) are. Reprojection rms (1.8–4.0 px) does not reveal it. Cause not established.
- Per-frame 3D distance Astra–ours: median 1.68 m (across 0.09, along 1.66, height 0.27).
- Net: path below the net top on 5/16 Astra shots (5, 7, 9, 11, 13) and 1/16 of ours (11).
- README, docs/index.md, site page and LinkedIn draft corrected. Next idea: tie consecutive shots together at the hit
  (same position) and bound the launch to the hitter's area in fit_rally.
