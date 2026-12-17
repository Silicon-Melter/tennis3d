#!/usr/bin/env python3
"""Evaluate zero-shot monocular depth (method A, A+) against the physics method B on synthetic rallies.

python scripts/eval_depth.py --n N --seed S --models a,b --every K --out DIR [--fake]
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from tennis3d import calib, metrics, physics_fit, render  # noqa: E402
from tennis3d.camera import sample_broadcast_camera  # noqa: E402
from tennis3d.depth_baseline import (  # noqa: E402
    ball_depth, ball_radius_px, court_mask, court_plane_depth, method_a, pixel_index,
)
from tennis3d.depth_models import FakeDepthModel, MODELS, load_model  # noqa: E402
from tennis3d.observe import observe  # noqa: E402
from tennis3d.physics import BALL_RADIUS  # noqa: E402
from tennis3d.rally import generate_rally  # noqa: E402

VARIANTS = {
    "A-median": ("median", False),
    "A-near": ("near", False),
    "A+-median": ("median", True),
    "A+-near": ("near", True),
}


def _nanstat(fn, values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return float(fn(values)) if values.size else float("nan")


def rally_metrics(est, gt, cam_true, cam_est):
    """Metrics on the evaluated frames: rmse, median |camera-Z error|, median 3D error, coverage."""
    est = np.asarray(est, dtype=float)
    valid = np.isfinite(est).all(axis=1)
    out = {
        "rmse_3d": metrics.rmse_3d(est, gt),
        "coverage": metrics.coverage(est),
        "median_depth_err": float("nan"),
        "median_err_3d": float("nan"),
    }
    if valid.any():
        z_est = est[valid] @ cam_est.R[2] + cam_est.t[2]
        z_true = gt[valid] @ cam_true.R[2] + cam_true.t[2]
        out["median_depth_err"] = float(np.median(np.abs(z_est - z_true)))
        out["median_err_3d"] = float(np.median(np.linalg.norm(est[valid] - gt[valid], axis=1)))
    return out


def _to_png(path, image):
    import cv2

    cv2.imwrite(str(path), image)


def _depth_png(depth, lo, hi):
    import cv2

    d = np.asarray(depth, dtype=np.float64)
    d = np.where(np.isfinite(d), d, hi)
    scaled = np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1)
    return cv2.applyColorMap((scaled * 255).astype(np.uint8), cv2.COLORMAP_TURBO)


def _save_examples(out_dir, tag, rgb, true_depth, model_depths):
    finite = true_depth[np.isfinite(true_depth)]
    lo, hi = (float(np.percentile(finite, 1)), float(np.percentile(finite, 99))) if finite.size else (0.0, 1.0)
    _to_png(out_dir / f"{tag}_rgb.png", np.ascontiguousarray(rgb[..., ::-1]))
    _to_png(out_dir / f"{tag}_true_depth.png", _depth_png(true_depth, lo, hi))
    for name, depth in model_depths.items():
        _to_png(out_dir / f"{tag}_{name}_depth.png", _depth_png(depth, lo, hi))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, default=5, help="number of rallies")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--models", default=",".join(MODELS), help="comma-separated names from MODELS")
    parser.add_argument("--every", type=int, default=5, help="evaluate every K-th frame")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fake", action="store_true", help="CPU smoke test: true background depth x 1.1")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    out_dir = args.out
    (out_dir / "examples").mkdir(parents=True, exist_ok=True)

    bg_holder = {}
    if args.fake:
        models = {"fake": FakeDepthModel(lambda rgb: bg_holder["depth"] * 1.1)}
    else:
        models = {}
        for name in [m.strip() for m in args.models.split(",") if m.strip()]:
            print(f"loading {name} ...", flush=True)
            models[name] = load_model(name, device=args.device, fp16=True)

    method_names = [f"{v}:{m}" for m in models for v in VARIANTS] + ["B"]
    results = []
    seconds = {name: [] for name in method_names}
    examples_saved = 0

    for i in range(args.n):
        rng = np.random.default_rng(args.seed + i)
        rally = generate_rally(rng)
        cam = sample_broadcast_camera(rng)
        obs = observe(
            rally, cam, rng, pix_sigma=1, dropout=0.1, false_pos_rate=0.02,
            hit_time_jitter=0.005, kp_sigma=1,
        )
        w, h = cam.width, cam.height
        n_frames = len(rally.xyz)
        gt = rally.xyz
        hit_frames = [e.frame for e in rally.events if e.kind == "hit"]
        first_hit = int(min(hit_frames)) if hit_frames else 0
        frames = [f for f in range(0, n_frames, args.every) if f >= first_hit]
        print(f"rally {i + 1}/{args.n}: {n_frames} frames, evaluating {len(frames)}", flush=True)

        try:
            cal = calib.calibrate(obs.court_kp_uv, w, h, obs.net_kp_uv)
        except Exception as exc:  # noqa: BLE001
            print(f"  calibration failed: {exc}", flush=True)
            results.append({"rally": i, "seed": args.seed + i, "error": f"calibration: {exc}"})
            continue
        plane, mask = court_plane_depth(cal), court_mask(cal)

        background = render.render_background(cam, rng)
        feet = render.player_positions(rally)
        nan_ball = np.full(3, np.nan)
        radius_all = ball_radius_px(cal, gt)
        z_true_all = gt @ cam.R[2] + cam.t[2]
        true_uv_all = cam.project(gt)

        est = {f"{v}:{m}": np.full((n_frames, 3), np.nan) for m in models for v in VARIANTS}
        times = {m: [] for m in models}
        diag = {m: [] for m in models}

        for k, f in enumerate(frames):
            players = (feet[0][f], feet[1][f])
            rgb, _ = render.render_frame(cam, background, gt[f], rally.vel[f], rally.fps, players)
            _, bg_depth = render.render_frame(cam, background, nan_ball, rally.vel[f], rally.fps, players)
            bg_holder["depth"] = bg_depth
            uv_f = obs.uv[f:f + 1]
            saved_depths = {}
            for mname, model in models.items():
                t0 = time.perf_counter()
                depth = model.predict(rgb)
                times[mname].append(time.perf_counter() - t0)
                for vname, (mode, align) in VARIANTS.items():
                    xyz = method_a(
                        lambda _j, d=depth: d, uv_f, cal, radius_all[f:f + 1], mode=mode,
                        align=align, precomputed=(plane, mask),
                    )
                    est[f"{vname}:{mname}"][f] = xyz[0]

                # Does the network see the ball? Raw depth at the true ball pixel.
                record = {
                    "frame": int(f), "z_true": float(z_true_all[f]), "z_bg": float("nan"),
                    "raw_median": float("nan"), "raw_near": float("nan"),
                }
                idx = pixel_index(true_uv_all[f], w, h)
                if idx is not None and np.isfinite(radius_all[f]):
                    col, row = idx
                    record["z_bg"] = float(bg_depth[row, col])
                    r_true = float(cam.K[0, 0] * BALL_RADIUS / z_true_all[f]) if z_true_all[f] > 0 else float("nan")
                    record["raw_median"] = ball_depth(depth, true_uv_all[f], r_true, "median")
                    record["raw_near"] = ball_depth(depth, true_uv_all[f], r_true, "near")
                diag[mname].append(record)
                saved_depths[mname] = depth
            if i == 0 and examples_saved < 2 and np.isfinite(uv_f).all():
                # The renderer's depth with the ball in it is the "true depth" picture.
                _, true_depth = render.render_frame(cam, background, gt[f], rally.vel[f], rally.fps, players)
                _save_examples(out_dir / "examples", f"frame{f:04d}", rgb, true_depth, saved_depths)
                examples_saved += 1
            if k % 10 == 0 or k == len(frames) - 1:
                print(f"  frame {f} ({k + 1}/{len(frames)})", flush=True)

        # Method B: same noisy uv and keypoints; the physics fit runs on the whole rally.
        t0 = time.perf_counter()
        try:
            est_b = physics_fit.reconstruct(
                obs.uv, obs.conf, obs.court_kp_uv, rally.fps, img_size=(w, h),
                net_kp_uv=obs.net_kp_uv, hit_times=obs.hit_times,
            )
            est_b = np.asarray(est_b, dtype=float).reshape(n_frames, 3)
        except Exception as exc:  # noqa: BLE001
            print(f"  method B failed: {exc}", flush=True)
            est_b = np.full((n_frames, 3), np.nan)
        b_seconds = (time.perf_counter() - t0) / max(n_frames, 1)

        entry = {"rally": i, "seed": args.seed + i, "n_frames": n_frames,
                 "n_eval": len(frames), "methods": {}, "diagnostic": diag}
        fa = np.array(frames, dtype=int)
        for name, e in est.items():
            m = rally_metrics(e[fa], gt[fa], cam, cal)
            m["sec_per_frame"] = float(np.mean(times[name.split(":", 1)[1]])) if frames else float("nan")
            entry["methods"][name] = m
        m = rally_metrics(est_b[fa], gt[fa], cam, cal)
        m["sec_per_frame"] = b_seconds
        entry["methods"]["B"] = m
        for name, m in entry["methods"].items():
            seconds[name].append(m["sec_per_frame"])
        results.append(entry)
        print(
            "  " + "  ".join(f"{n}={m['rmse_3d']:.2f}" for n, m in entry["methods"].items()), flush=True,
        )

    with open(out_dir / "results.json", "w") as handle:
        json.dump(results, handle, indent=1, default=float)
    summary = _summary(results, list(models), method_names, args)
    (out_dir / "summary.md").write_text(summary)
    print(summary)


def _summary(results, model_names, method_names, args):
    good = [r for r in results if "methods" in r]
    lines = [
        f"# Depth baseline vs physics: {len(good)} rallies, seed {args.seed}, every {args.every} frames"
        + (" (FAKE depth model)" if args.fake else ""),
        "",
        "Metrics on evaluated frames from the first hit on. RMSE columns: median and p90 over rallies;"
        " depth error: median over rallies of the per-rally median |camera-Z error| (m);"
        " coverage: mean over rallies.",
        "",
        "| method | RMSE median (m) | RMSE p90 (m) | depth err (m) | coverage | s/frame |",
        "|---|---|---|---|---|---|",
    ]
    for name in method_names:
        def col(key):
            return [r["methods"][name][key] for r in good if name in r["methods"]]
        label = name.replace(":", " ")
        lines.append(
            f"| {label} | {_nanstat(np.median, col('rmse_3d')):.3f} | "
            f"{_nanstat(lambda v: np.percentile(v, 90), col('rmse_3d')):.3f} | "
            f"{_nanstat(np.median, col('median_depth_err')):.3f} | "
            f"{_nanstat(np.mean, col('coverage')):.2f} | "
            f"{_nanstat(np.mean, col('sec_per_frame')):.3f} |"
        )
    lines += [
        "", "## Does the network see the ball?", "",
        "Raw (unaligned) depth at the true ball pixel. 'ball-bg' is raw minus the true background Z there;"
        " a network that sees the ball would give values near z_true, i.e. clearly less than the background.",
        "",
        "| model | frames | median raw - z_true (m) | median raw - z_bg (m) | median z_bg - z_true (m) "
        "| frac raw closer to ball than to bg |",
        "|---|---|---|---|---|---|",
    ]
    for model in model_names:
        for read in ("raw_median", "raw_near"):
            recs = [d for r in good for d in r["diagnostic"].get(model, [])]
            ok = [d for d in recs if np.isfinite(d[read]) and np.isfinite(d["z_bg"])]
            if not ok:
                lines.append(f"| {model} {read} | 0 | nan | nan | nan | nan |")
                continue
            raw = np.array([d[read] for d in ok])
            zt = np.array([d["z_true"] for d in ok])
            zb = np.array([d["z_bg"] for d in ok])
            closer = np.abs(raw - zt) < np.abs(raw - zb)
            lines.append(
                f"| {model} {read} | {len(ok)} | {np.median(raw - zt):.2f} | {np.median(raw - zb):.2f} | "
                f"{np.median(zb - zt):.2f} | {closer.mean():.2f} |"
            )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
