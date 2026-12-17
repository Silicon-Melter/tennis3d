"""Compare methods B and C on the same simulated broadcast inputs."""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from tennis3d import lift, physics_fit
from tennis3d.calib import calibrate
from tennis3d.camera import sample_broadcast_camera
from tennis3d.metrics import coverage, match_bounces, rmse_3d
from tennis3d.observe import observe
from tennis3d.rally import generate_rally


def _lift_bounces(xyz):
    """Find interior local height minima under 0.15 m and return (N_bounce, 2) in metres."""
    z = xyz[:, 2]
    minima = (z[1:-1] < 0.15) & (z[1:-1] < z[:-2]) & (z[1:-1] <= z[2:])
    return xyz[1:-1, :2][minima]


def _rally_scores(xyz, truth, predicted_bounces, true_bounces, seconds):
    """Score a single reconstruction and its ground contacts in metres."""
    rmse = rmse_3d(xyz, truth)
    errors, missed, spurious = match_bounces(predicted_bounces, true_bounces)
    return {
        "rmse_m": rmse if np.isfinite(rmse) else None,
        "coverage": coverage(xyz),
        "bounce_errors_m": errors.tolist(),
        "bounce_missed": missed,
        "bounce_spurious": spurious,
        "seconds": seconds,
    }


def _summarize(rallies, method):
    scores = [rally[method] for rally in rallies]
    rmses = [score["rmse_m"] for score in scores if score["rmse_m"] is not None]
    bounce_errors = [error for score in scores for error in score["bounce_errors_m"]]
    return {
        "rmse_median_m": float(np.median(rmses)) if rmses else None,
        "rmse_p90_m": float(np.percentile(rmses, 90)) if rmses else None,
        "rmse_max_m": max(rmses) if rmses else None,
        "bounce_median_m": float(np.median(bounce_errors)) if bounce_errors else None,
        "bounce_missed": sum(score["bounce_missed"] for score in scores),
        "bounce_spurious": sum(score["bounce_spurious"] for score in scores),
        "coverage": float(np.mean([score["coverage"] for score in scores])),
        "seconds_per_rally": float(np.mean([score["seconds"] for score in scores])),
    }


def _evaluate(model, n, seed, device):
    rallies = []
    for i in range(n):
        rng = np.random.default_rng(seed + i)
        rally = generate_rally(rng)
        size = ((1280, 720), (1920, 1080))[rng.integers(2)]
        camera = sample_broadcast_camera(rng, *size)
        obs = observe(
            rally, camera, rng, pix_sigma=1, dropout=0.1, false_pos_rate=0.02,
            hit_time_jitter=0.005, kp_sigma=1,
        )
        inputs = obs.uv, obs.conf, obs.court_kp_uv, rally.fps
        context = dict(img_size=size, net_kp_uv=obs.net_kp_uv, hit_times=obs.hit_times)
        true_bounces = np.array([event.xyz[:2] for event in rally.events if event.kind == "bounce"])

        start = perf_counter()
        physics = physics_fit.reconstruct(*inputs, **context)
        physics_seconds = perf_counter() - start

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = perf_counter()
        learned = lift.reconstruct(*inputs, **context, model=model)
        learned_bounces = _lift_bounces(learned)
        learned_seconds = perf_counter() - start

        # The method B reconstruction API returns only frame positions. Recover
        # native contacts for scoring using the same noisy landmark calibration.
        fitted_camera = calibrate(obs.court_kp_uv, *size, obs.net_kp_uv)
        fit = physics_fit.fit_rally(obs.uv, obs.conf, fitted_camera, rally.fps, obs.hit_times)
        physics_bounces = physics_fit.fitted_bounces(fit)

        rallies.append({
            "seed": seed + i,
            "B": _rally_scores(physics, rally.xyz, physics_bounces, true_bounces, physics_seconds),
            "C": _rally_scores(learned, rally.xyz, learned_bounces, true_bounces, learned_seconds),
        })
    return {"n": n, "seed": seed, "B": _summarize(rallies, "B"), "C": _summarize(rallies, "C"), "rallies": rallies}


def _markdown(results):
    rows = [
        "# Tennis lifting evaluation",
        "",
        f"{results['n']} synthetic rallies with realistic noise, starting at seed {results['seed']}.",
        "",
        "| Metric | B (physics) | C (learned) |",
        "| --- | ---: | ---: |",
    ]
    metrics = (
        ("Median 3D RMSE (m)", "rmse_median_m"),
        ("P90 3D RMSE (m)", "rmse_p90_m"),
        ("Max 3D RMSE (m)", "rmse_max_m"),
        ("Median matched bounce error (m)", "bounce_median_m"),
        ("Missed bounces", "bounce_missed"),
        ("Spurious bounces", "bounce_spurious"),
        ("Mean frame coverage", "coverage"),
        ("Mean seconds per rally", "seconds_per_rally"),
    )
    for label, key in metrics:
        values = [
            "—" if value is None else f"{value:.4f}" if isinstance(value, float) else str(value)
            for value in (results["B"][key], results["C"][key])
        ]
        rows.append(f"| {label} | {values[0]} | {values[1]} |")
    rows.extend((
        "",
        "RMSE uses finite predicted frames. Bounce matching uses a 2 m tolerance.",
        "Timing covers reconstruction, including landmark calibration for B.",
        "",
    ))
    return "\n".join(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.n < 1:
        parser.error("--n must be positive")

    device = torch.device(args.device)
    model = lift.load(args.ckpt, device)
    results = _evaluate(model, args.n, args.seed, device)
    summary = _markdown(results)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (args.out / "summary.md").write_text(summary, encoding="utf-8")
    print(summary, end="")


if __name__ == "__main__":
    main()
