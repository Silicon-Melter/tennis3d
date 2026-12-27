# tennis3d: 3D tennis ball paths from one camera, with classical CV and physics

An open, measured rebuild of OpenAI's GPT-6.3 Astra tennis demo. It recovers the ball's 3D flight from one fixed camera
by calibrating from the court lines and fitting real ball physics (gravity, drag, spin, bounce), and it benchmarks
that against zero-shot depth networks and a learned 2D→3D model on simulated rallies with exact 3D ground truth.

![3D reconstruction of the rally in OpenAI's Astra tennis demo: overhead bounce map, rotating 3D view, per-shot speed, net clearance and in/out call](docs/media/demo.gif)

*The last 6 s of the rally in OpenAI's GPT-6.3 Astra demo clip, reconstructed by the hybrid method (H). Left: every first
bounce seen from above. Right: the 3D path with its shadow, and the current shot's speed, net clearance and call.
Full 26 s video: [docs/media/demo.mp4](docs/media/demo.mp4). OpenAI's footage itself is not included.*

<img src="docs/media/close-call.png" width="600" alt="The close call: shot 16 lands on the right singles sideline, IN by a margin of 1.3 cm">

*The closest call of the rally (shot 16, bounce at about 24.8 s): IN. This run says 1.3 cm; across runs it is 1–8 cm, so
"in by a few cm" is the honest reading (1 px is 1–2 cm at the far sideline).*

## Results (30 held-out simulated rallies, realistic tracker noise)

| Method | Median 3D error | Worst rally | In/out calls | Close calls (≤25 cm) | Time per rally |
|---|---|---|---|---|---|
| A+ zero-shot depth (Depth Pro / DA-V2, court-aligned)* | 6.4–6.7 m | — | — | — | 0.1–0.6 s/frame, GPU |
| B calibration + physics fit | 6.7 cm | 46 cm | 151/153 | 7/7 | 4.2 s, CPU |
| C learned lifting (transformer) | 12.1 cm | 26 cm | 120/153 | 0/7 | 0.03 s |
| **H hybrid (C starts B)** | **6.4 cm** | **12.6 cm** | **152/153** | **7/7** | 2.3 s, CPU |

\*20 other rallies from the same simulator.

On OpenAI's demo clip (not included here) the pipeline took 46 s on a CPU for 26 s of video. It reconstructed 16 shots,
each fitted to 1.8–4.0 px, and called the closest bounce (on the sideline) in by a few cm. The clip has no ground truth, and the hit times
were picked by hand and checked frame by frame. See [the write-up](https://noppawit-earth.github.io/projects/tennis3d/) for details and limits.

## How it works

```
court lines ──► camera calibration (K, R, t)        ─┐
video ──► ball track (background subtraction + colour) ─┼─► physics fit per shot ──► 3D path, bounces, in/out
hit times (audio onsets / by hand)                    ─┘     (RK4: gravity, drag, Magnus, bounce;
                                                              robust least squares on reprojection error)
```

| Module | What |
|---|---|
| `tennis3d/physics.py`, `rally.py` | Ball physics (drag, Magnus force, bounce with friction) and a rally generator |
| `tennis3d/camera.py`, `render.py`, `observe.py` | Broadcast camera, OpenCV renderer, tracker-noise model |
| `tennis3d/calib.py` | Calibration from the 14 court keypoints and the net top |
| `tennis3d/physics_fit.py` | Method B: multiple-shooting fit of each rally |
| `tennis3d/depth_baseline.py`, `depth_models.py` | Method A / A+: zero-shot depth networks |
| `tennis3d/lift.py`, `lift_data.py` | Method C: learned 2D→3D lifting |
| `tennis3d/hybrid.py` | Method H: C's output as B's starting guess |
| `tennis3d/metrics.py`, `bench.py` | 3D RMSE, bounce error, in/out accuracy, the benchmark |
| `tennis3d/video_front.py`, `scripts/run_clip.py` | Front end for a real fixed-camera clip |
| `tennis3d/demo.py`, `scripts/demo_video.py` | Demo video (overlay, 3D view, bounce map, close-call zoom) |

Court frame: origin at the centre of the court on the ground, x across, y along, z up; metres and seconds.

## Install and run

```bash
pip install -r requirements.txt            # numpy, scipy, opencv (methods B, H, the simulator)
pip install -r requirements-gpu.txt        # torch, transformers (methods A and C)
python -m pytest -q                        # about 280 tests

# train C on simulated rallies (about 14 h on an RTX 3070 for 120k steps)
python scripts/train_lift.py --steps 120000 --out runs/lift
# benchmark B, C and H
python -m tennis3d.bench --ckpt runs/lift/last.pt --n 30 --seed 11000 --out results/bench
# depth baselines
python scripts/eval_depth.py --n 20 --seed 9000 --out results/depth
# a real clip: needs rough court keypoints (JSON) and optional hit times
python scripts/run_clip.py --video clip.mp4 --wav clip.wav --rough kp.json --ckpt runs/lift/last.pt --out results/clip --hits 2.74,4.37,...
python scripts/demo_video.py --video clip.mp4 --results results/clip/results.json --out demo.mp4 --method H
```

## Limits

- The accuracy figures come from simulation. No public real tennis dataset has 3D ball truth.
- Automatic hit detection is not solved for real clips: hits are given by hand (`--hits`).
- C was trained at 50 fps with one camera family and does not transfer to other frame rates; B and H work at any fps.
- B can give slightly different results on ARM and x86 for some rallies.

## License

MIT, see [LICENSE](LICENSE). The OpenAI demo clip is not included and is not covered by this license.
