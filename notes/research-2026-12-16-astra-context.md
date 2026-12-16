# Research: the GPT-6.3 Astra vision hype (2026-12-16)

"Astra 6.3" = OpenAI **GPT-6.3 Astra**, launched 2026-12-11. It takes text, images, audio and video as native input
(video through frame sampling with the `video_read` tool). API price is $8 per 1M input tokens and $40 per 1M output tokens (ToolColumn, not checked against OpenAI).

## Viral vision demos found (mostly X, some LinkedIn), with what classical/specialist CV can do

| Demo | Reach | Evidence | Can a simple CV or specialist model do it? |
|---|---|---|---|
| Taxi window: name each passing car + KBB price | ~1.5M views, ~14k likes | no accuracy reported | Mostly: detector + make/model classifier (Stanford Cars-style); the price needs a lookup table |
| Webcam dodge-roll → game movement ("mocap") | thread | clip/prompt/code unpublished | Yes: MediaPipe/RTMPose pose + rules, real-time on CPU |
| Object detection / PPE auto-labelling (Ultralytics UL37) | vendor page | Astra mAP50 0.574, $32.58 / 1k images, 3.9 s/img; 0.000 on DeepPCB | Yes: a fine-tuned YOLO is the standard tool for this; Ultralytics itself sells Astra only as a labeller for YOLO |
| Silent lip-reading (NBA/NFL clips) | 3.2M + 600k views | blind test: Astra alone 8.2% words (15/184); open-source lip-reading models alone 28.3–60.9% | A specialist model beats it; Astra only reached 71.7% when it ran four open-source models as tools |
| Shredded paper reassembly in 20 min | X / IG reels | unverified, pieces laid out by hand | Partly: classic edge/colour matching solvers exist; not trivial |
| PIN from hand video (4/5), password from eye reflection, screen through a paper-covered webcam | many | unverified; eye-reflection test failed independently | Out of scope: surveillance; do not build |
| House listing → walkable 3D, Roblox from drawings, video editing | LinkedIn (Will Francis, 70 reactions) | promo, no failures shown | No: generative/agentic, not a CV task |

Other counter-evidence: the AA-Omniscience hallucination rate went up 5 points to 64% (Machine Herald). A "Hard Vision, Easy Vision" paper (GPT-6 Astra, not 6.3)
reports gaps in metric geometry and dense prediction.

## Gap
Search found few LinkedIn posts (LinkedIn is behind a login). The owner's own feed is the real source of which demos to rebuild.

## Tennis 3D trajectory from one camera (OpenAI's own launch demo)
- Input: an **AI-generated** 28 s clip from one camera behind the server; the model also used audio (sound of racket hits).
  Output: a trail on the clip, a net-clearance view and an overhead bounce view. ~627k views.
- **No accuracy, cost or runtime published.** OpenAI names no tools or method. Arvind Narayanan says the overhead view puts a
  bounce outside the line when the clip shows it inside (not checked frame by frame). Roboflow on the previous Astra:
  "not a per-frame tracker", it "belongs on top of a dedicated detector".
- Classical pipeline: court keypoints → camera calibration (court 23.77 × 10.97 m, net 0.914 m at the centre) → TrackNet
  ball track (RacketVision tennis: P 0.945, R 0.880) → hit/bounce events (trajectory kinks + audio onsets) → fit projectile
  motion (gravity + drag) between events by reprojection error (bounce on z=0; gravity fixes metric scale) → render views.
- The gap to exploit: ground truth. A synthetic rally with known 3D gives cm-level errors for both methods.
