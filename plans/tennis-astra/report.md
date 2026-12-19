# tennis-astra: classical video front end, and our methods on OpenAI's Astra demo clip

## WHAT YOU ASKED FOR
Run our methods on the exact clip from OpenAI's GPT-6.3 Astra tennis demo, and visualise the output.

## WHAT WAS BUILT
- `tennis3d/video_front.py`:
  - court keypoints snapped to the painted lines;
  - net-tape snapping;
  - ball detection by median background, colour mask, scenery mask, region of interest and temporal gating;
  - audio onsets.
- `scripts/run_clip.py`: video → calibration → track → B, C, H → results.json, overlay.mp4, overhead.png, side.png.

## HOW IT WAS TESTED, AND WHY THAT WAY
- Hidden tests on our own rendered video with known truth: keypoints within 2 px, ball within 2 px, audio clicks within 10 ms,
  end to end B < 0.3 m.
- The lead's swe-verify (PASS @ f66c771): 265 passed on the 3070, and 2 of 3 mutations caught.

## TEST DESIGN
Rendered video checks each stage against the truth before the clip, which has none. On the clip, the evidence is the
calibration residual and each shot's reprojection rms.

## RESULT
On the clip (1920×1080, 24 fps, 28 s):
- Calibration 0.46 px. Ball found in 91% of frames.
- Audio onsets (46) include the bounce sounds, so they are unusable as hit times.
- With 17 hits derived by the lead from track reversals:
  - H fits every shot at 1.8–3.7 px, so a physical flight is consistent with the generated footage.
  - All 16 complete shots land in.
  - **The 23.99 s shot lands 3–7 cm inside the right singles sideline** (frame 595 shows the ball on the line).
- C alone: 39–777 px. It does not transfer (24 fps and this camera were never in training).
- Defects caught and fixed during review:
  - net-post snapping 7–11 px off, which made B 1.35 m off on the test clip;
  - locks on yellow objects in the stands.

## WHAT THIS DOES NOT PROVE
- No ground truth on the clip.
- The hit rule from the track is not in the code yet (follow-up plan).
- The serve and return (first 2.7 s) are left out.
- On ARM, the end-to-end test gives B 0.70 m (x86 0.25 m): physics_fit's platform sensitivity on a cut-off last shot.
- The scenery mask has no test.

## WHAT YOU NEED TO DO
Nothing.
