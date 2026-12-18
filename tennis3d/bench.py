"""Benchmark physics, learned lifting, and their hybrid on synthetic tennis rallies."""

import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from . import hybrid, lift, physics_fit
from .calib import calibrate
from .camera import sample_broadcast_camera
from .metrics import call_accuracy, match_bounces, rmse_3d
from .observe import observe
from .rally import generate_rally


REALISTIC = dict(pix_sigma=1, dropout=0.1, false_pos_rate=0.02, hit_time_jitter=0.005, kp_sigma=1)
CONDITIONS = {
    "realistic": REALISTIC,
    "pix0": dict(REALISTIC, pix_sigma=0),
    "pix2": dict(REALISTIC, pix_sigma=2),
    "pix4": dict(REALISTIC, pix_sigma=4),
    "drop0": dict(REALISTIC, dropout=0),
    "drop30": dict(REALISTIC, dropout=0.3),
}
METHODS = ("B", "C", "H")
_model = None


def _init_worker(ckpt):
    global _model
    torch.set_num_threads(1)
    _model = lift.load(ckpt, "cpu")


def _lift_bounces(xyz):
    """Return (M, 2) bounce positions in metres from (N, 3) lifted positions."""
    z = xyz[:, 2]
    minima = (z[1:-1] < 0.15) & (z[1:-1] < z[:-2]) & (z[1:-1] <= z[2:])
    return xyz[1:-1, :2][minima]


def _score(seed, xyz, bounces, rally, true_bounces, seconds):
    """Score (N, 3) positions and (M, 2) bounces in metres, with runtime in seconds."""
    rmse = rmse_3d(xyz, rally.xyz)
    errors, missed, spurious = match_bounces(bounces, true_bounces)
    return {
        "seed": seed,
        "rmse_m": rmse if np.isfinite(rmse) else None,
        "bounce_errors_m": errors.tolist(),
        "bounce_missed": missed,
        "bounce_spurious": spurious,
        "call_accuracy": call_accuracy(bounces, rally.events),
        "seconds": seconds,
    }


def _evaluate_rally(condition, seed):
    """Run all three methods on the same observation and return scores and fit counts."""
    rng = np.random.default_rng(seed)
    rally = generate_rally(rng)
    size = ((1280, 720), (1920, 1080))[rng.integers(2)]
    camera = sample_broadcast_camera(rng, *size)
    obs = observe(rally, camera, rng, **CONDITIONS[condition])
    inputs = obs.uv, obs.conf, obs.court_kp_uv, rally.fps
    context = dict(img_size=size, net_kp_uv=obs.net_kp_uv, hit_times=obs.hit_times, model=_model)

    start = perf_counter()
    calibrated = calibrate(obs.court_kp_uv, *size, obs.net_kp_uv)
    fitted = physics_fit.fit_rally(obs.uv, obs.conf, calibrated, rally.fps, obs.hit_times)
    physics_seconds = perf_counter() - start

    start = perf_counter()
    learned = lift.reconstruct(*inputs, **context)
    learned_seconds = perf_counter() - start

    before = physics_fit.FIT_STATS.copy()
    start = perf_counter()
    refined = hybrid.fit(*inputs, **context)
    hybrid_seconds = perf_counter() - start
    fit_stats = {key: count - before[key] for key, count in physics_fit.FIT_STATS.items()}

    true_bounces = [event.xyz[:2] for event in rally.events if event.kind == "bounce"]
    scores = {
        method: _score(seed, xyz, bounces, rally, true_bounces, seconds)
        for method, xyz, bounces, seconds in (
            ("B", fitted.xyz, physics_fit.fitted_bounces(fitted), physics_seconds),
            ("C", learned, _lift_bounces(learned), learned_seconds),
            ("H", refined.xyz, physics_fit.fitted_bounces(refined), hybrid_seconds),
        )
    }
    return condition, scores, fit_stats


def _summarize(rallies):
    """Aggregate per-rally position errors in metres, call counts, and wall seconds."""
    rmses = [rally["rmse_m"] for rally in rallies if rally["rmse_m"] is not None]
    bounce_errors = [error for rally in rallies for error in rally["bounce_errors_m"]]
    return {
        "rmse_median_m": float(np.median(rmses)) if rmses else None,
        "rmse_p90_m": float(np.percentile(rmses, 90)) if rmses else None,
        "rmse_max_m": max(rmses) if rmses else None,
        "bounce_median_m": float(np.median(bounce_errors)) if bounce_errors else None,
        "bounce_missed": sum(rally["bounce_missed"] for rally in rallies),
        "bounce_spurious": sum(rally["bounce_spurious"] for rally in rallies),
        "call_accuracy": {
            key: sum(rally["call_accuracy"][key] for rally in rallies)
            for key in ("n", "correct", "close_n", "close_correct")
        },
        "seconds_per_rally": float(np.mean([rally["seconds"] for rally in rallies])),
    }


def _format_value(value):
    return "—" if value is None else f"{value:.4f}"


def _markdown(results):
    """Format one table of aggregate metrics and hybrid shot counts per condition."""
    rows = ["# Tennis 3D benchmark", ""]
    for condition, methods in results.items():
        rows.extend((
            f"## {condition}",
            "",
            "| Method | Median RMSE (m) | P90 RMSE (m) | Max RMSE (m) | Median bounce error (m) "
            "| Missed bounces | Call accuracy | Close-call accuracy | Mean seconds per rally |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ))
        for method, data in methods.items():
            summary = data["summary"]
            errors = [
                _format_value(summary[key])
                for key in ("rmse_median_m", "rmse_p90_m", "rmse_max_m", "bounce_median_m")
            ]
            calls = summary["call_accuracy"]
            cells = [
                method, *errors, str(summary["bounce_missed"]),
                f"{calls['correct']}/{calls['n']}", f"{calls['close_correct']}/{calls['close_n']}",
                _format_value(summary["seconds_per_rally"]),
            ]
            rows.append("| " + " | ".join(cells) + " |")
        stats = methods["H"]["fit_stats"]
        rows.extend(("", f"H used {stats['guided']} guided fits and {stats['fallback']} fallback fits.", ""))
    return "\n".join(rows)


def main():
    """Run the benchmark and write results.json and summary.md to the output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--procs", type=int, default=4)
    parser.add_argument("--conditions", choices=("full", "quick"), default="full")
    args = parser.parse_args()
    if args.n < 1 or args.procs < 1:
        parser.error("--n and --procs must be positive")
    if args.seed < 0:
        parser.error("--seed must be non-negative")

    conditions = CONDITIONS if args.conditions == "full" else ("realistic",)
    results = {condition: {method: {"rallies": []} for method in METHODS} for condition in conditions}
    for methods in results.values():
        methods["H"]["fit_stats"] = {"guided": 0, "fallback": 0}

    with ProcessPoolExecutor(
        max_workers=args.procs, mp_context=mp.get_context("spawn"),
        initializer=_init_worker, initargs=(args.ckpt,),
    ) as pool:
        futures = [
            pool.submit(_evaluate_rally, condition, seed)
            for condition in conditions for seed in range(args.seed, args.seed + args.n)
        ]
        for future in as_completed(futures):
            condition, scores, stats = future.result()
            methods = results[condition]
            for method, score in scores.items():
                methods[method]["rallies"].append(score)
            for key, count in stats.items():
                methods["H"]["fit_stats"][key] += count
            rmses = " ".join(f"{method}={_format_value(scores[method]['rmse_m'])}" for method in METHODS)
            print(f"{condition} seed={scores['B']['seed']} RMSE (m) {rmses}", flush=True)

    for methods in results.values():
        for data in methods.values():
            rallies = data["rallies"]
            rallies.sort(key=lambda rally: rally["seed"])
            data["summary"] = _summarize(rallies)

    summary = _markdown(results)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (args.out / "summary.md").write_text(summary, encoding="utf-8")
    print(summary, end="")


if __name__ == "__main__":
    main()
