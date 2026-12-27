---
title: "Rebuilding OpenAI's tennis demo with classical computer vision"
date: 2026-12-26
tags: [computer vision, physics, tennis, benchmark]
layout: default
---

# Rebuilding OpenAI's tennis demo with classical computer vision

*One camera, a 3D tennis ball path, and the question nobody answered: how accurate is it?*

## 1. What I looked at and why

On 11 December OpenAI launched GPT-6.3 Astra. One of its launch demos was a 28-second tennis rally filmed from one
camera behind the baseline. The model drew the ball's path on the video, a view of how high it cleared the net, and an
overhead map of where it bounced. The clip had about 627k views.

The demo didn't give an accuracy, a cost or a runtime. OpenAI didn't say what method or tools the model used, and the clip itself
is AI-generated. Arvind Narayanan pointed out that the overhead view seems to put one bounce outside a line where the
video shows it inside.

Reconstructing a ball in 3D from one camera is an old problem, and sports broadcasters solve it every day. So I asked
a narrow question: **how well does a classical pipeline do on the same task, measured on data where the true answer is
known exactly?**

## 2. The problem

One camera gives a 2D image, and depth is lost. Two things make tennis solvable anyway:

| Prior knowledge | What it gives |
|---|---|
| The court has standard sizes (23.77 × 10.97 m, net 0.914 m at the centre) | The camera's position and lens from the court lines, which is full calibration |
| A tennis ball is a projectile (gravity, drag, spin, bounce) | Gravity's 9.81 m/s² fixes the **metric scale**: a ball can only fall so fast |

The hard part is **evaluation**. I found no public real tennis dataset with true 3D ball positions. (The papers in this
area, such as SynthNet at MMSports'24 and the WACV'26 table-tennis uplifting work, also train and test on synthetic data.)
So I built a simulator: a physically modelled ball with drag, Magnus force from spin and bounces with friction; a broadcast-style camera;
a renderer; and realistic tracker noise (pixel jitter, missed detections, false positives). Every simulated rally has
the exact 3D truth.

## 3. Four methods

| | Method | Idea |
|---|---|---|
| **A** | Zero-shot depth networks (Depth Pro, Depth Anything V2 metric) | Read the predicted depth at the ball's pixel and project it to 3D. **A+** rescales the depth to match the known court, to give the networks their best chance. |
| **B** | Calibration + physics fit | Calibrate from the court lines, then for each shot find the launch position, velocity and spin whose simulated flight best matches the 2D track (multiple shooting with a robust least-squares loss). This is the batch form of a Kalman smoother. |
| **C** | Learned 2D→3D lifting | A small temporal transformer trained only on simulated rallies (120k steps, about 14 h on an RTX 3070). |
| **H** | Hybrid C→B | C's guess is the starting point of B's fit. |

## 4. Results on 30 held-out simulated rallies

Realistic tracker noise; error is 3D RMSE per rally.

| Method | Median error | Worst rally | In/out calls (of 153) | Close calls ≤25 cm (of 7) | Time per rally (CPU) |
|---|---|---|---|---|---|
| A+ depth networks* | 6.4–6.7 m | — | — | — | 0.1–0.6 s/frame (GPU) |
| B physics | **6.7 cm** | 46 cm | 151 | 7 | 4.2 s |
| C learned | 12.1 cm | 26 cm | 120 | 0 | 0.03 s |
| **H hybrid** | **6.4 cm** | **12.6 cm** | **152** | **7** | 2.3 s |

\*A was measured on 20 other rallies from the same simulator. Its best variant (A+, court-aligned) is still about 100× worse than B.

How the error changes with tracker noise (median / worst, metres):

| Condition | B | C | H |
|---|---|---|---|
| perfect 2D | 0.033 / 0.081 | 0.122 / 0.220 | 0.033 / 0.082 |
| 2 px noise | 0.116 / 1.524 | 0.131 / 0.260 | 0.113 / 0.307 |
| 4 px noise | 0.281 / 2.688 | 0.161 / 0.297 | 0.273 / 0.992 |
| 30% detections dropped | 0.069 / 0.671 | 0.157 / 0.266 | 0.068 / 0.148 |

What the numbers say:
- **Depth networks fail at this task.** At the ball's few pixels the predicted depth follows the court *behind* the
  ball. Its correlation with the background's depth is 0.64, and with the ball's only 0.30. They were trained to produce plausible
  scenes, not to measure a 6.7 cm object in flight.
- **Physics is accurate but has a tail.** When the fit starts badly it can land in a wrong solution (worst rally 46 cm).
- **The learned model is smooth but blind to bounces.** It rounds off the sharp change of direction at a bounce, which is
  exactly where the in/out call is decided, so it gets 0 of 7 close calls.
- **The hybrid takes the best of both.** The network gives a good starting guess and physics makes it exact. It halves B's
  runtime and cuts its worst case from 46 cm to 13 cm.

## 5. On OpenAI's own clip

I ran the same pipeline on the demo clip (24 fps, 1920×1080) on a CPU, at no cost:

| Step | Result |
|---|---|
| Camera calibration from the court lines | 0.46 px reprojection error |
| Ball found by background subtraction + colour | 91% of frames |
| Shots reconstructed | 16, each fitted to 1.8–4.0 px |
| First bounces | all 16 in, alternating sides |
| The close call (shot at 23.97 s, bounce at about 24.8 s) | **IN by a few cm** on the right singles sideline |
| Runtime | 46 s for 26 s of video, CPU only |

A real ball flight (gravity, drag, spin and bounce) fits each shot of this *generated* video to within a few pixels, but often
only by starting the shot in the wrong place (see section 6), so this doesn't show that the video's ball motion is physical.

![Overhead bounce map, rotating 3D view and per-shot stats for the last 6 s of the rally](media/demo.gif)

*The last 6 s of the rally, reconstructed by the hybrid method. Left: every first bounce from above. Right: the 3D path
with its shadow, and the current shot's speed, net clearance and call. [Full 26 s video](media/demo.mp4). OpenAI's
footage itself is not shown here; watch it in their launch post.*

![Shot 16 lands on the right singles sideline: IN](media/close-call.png)

## 6. What this does not prove

I'd rather list the limits than have someone else find them:

- **No ground truth on the clip.** It is AI-generated. On the clip I can only show that the reconstruction is
  *consistent* with the image (low reprojection error, plausible bounces), not that it is *correct*. The cm-level accuracy figures come from
  simulation.
- **On this clip our shot starts are wrong.** Only the bounces are well pinned down. At 14 of 16 hits our path starts away
  from the player: seven of the eight far-side shots start 2–6 m from the net, and most near-side shots 7–10 m behind the baseline. The path
  jumps by a median of 7.6 m (up to 15 m) from one shot to the next, so speeds and net clearances on this clip can't be
  trusted. The low pixel error hid this: along the line of sight, one camera barely sees depth.
- **The close-call margin isn't stable.** Different runs gave 1.3, 3.1, 6.6 and 8.4 cm, all IN. At the far sideline one
  pixel is 1–2 cm, so "in by a few cm" is the honest claim.
- **The hit times were picked by hand.** I took them from the ball track and the hit sounds, then checked each one frame by frame.
  I tried four automatic hit detectors. They passed their simulated tests but failed on this clip, so this part of the
  pipeline is not finished.
- **The learned model did not transfer.** It was trained at 50 fps with another camera; on the 24 fps clip it is off by
  39–777 px. The physics fit works at any frame rate.
- **The renders are simple.** Depth networks may do better on real footage than on my flat-shaded renders, but the few-pixel ball
  is the same problem in real video.
- **Astra published no accuracy figures.** I compared against the path its launch page shows ([video](media/astra-vs-ours-3d.mp4)):
  first bounces agree to a median of 36 cm, and the closest call differs (Astra out by 9.6 cm, ours in by 1.3 cm).

## 7. The point

General multimodal models are impressive at open-ended questions. But this task has **known geometry and known
physics**, and using them gives centimetre accuracy, a runtime of seconds on a CPU, zero cost, and a method where every
number can be checked. Use the right tool for the job, and measure it.

Code, simulator and benchmark: [github.com/Silicon-Melter/tennis3d](https://github.com/Silicon-Melter/tennis3d)
