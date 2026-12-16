"""Read and write synthetic tennis benchmark datasets."""

import argparse
from pathlib import Path

import numpy as np

from .camera import sample_broadcast_camera
from .observe import _in_image, observe
from .rally import generate_rally

_KEYS = (
    "t", "xyz_gt", "uv_gt", "uv_obs", "conf", "is_false_pos", "visible", "event_kind",
    "event_time", "event_frame", "event_xyz", "event_is_in", "K", "R", "t_cam", "fps",
    "img_size", "court_kp_uv", "net_kp_uv", "hit_times",
)


def save_rally(path, rally, cam, obs):
    """Save a rally with times in seconds, positions in metres, and image coordinates in pixels."""
    uv = cam.project(rally.xyz)
    events = rally.events
    visible = getattr(obs, "_visible_before_dropout", None)
    if visible is None:
        visible = _in_image(uv, cam)
    np.savez(
        path,
        t=rally.t,
        xyz_gt=rally.xyz,
        uv_gt=uv,
        uv_obs=obs.uv,
        conf=obs.conf,
        is_false_pos=obs.is_false_pos,
        visible=visible,
        event_kind=np.array([event.kind for event in events], dtype=str),
        event_time=np.array([event.time for event in events], dtype=np.float64),
        event_frame=np.array([event.frame for event in events], dtype=np.int64),
        event_xyz=np.array([event.xyz for event in events], dtype=np.float64).reshape(-1, 3),
        event_is_in=np.array(
            [-1 if event.is_in is None else int(event.is_in) for event in events], dtype=np.int64,
        ),
        K=cam.K,
        R=cam.R,
        t_cam=cam.t,
        fps=np.float64(rally.fps),
        img_size=np.array([cam.width, cam.height], dtype=np.int64),
        court_kp_uv=obs.court_kp_uv,
        net_kp_uv=obs.net_kp_uv,
        hit_times=obs.hit_times,
    )


def load_rally(path) -> dict:
    """Load the benchmark arrays from a single NPZ file in their original units."""
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in _KEYS}


def make_dataset(out_dir, n, seed, **observe_kwargs) -> list[Path]:
    """Write n seeded rallies with one camera each and return their NPZ paths."""
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    paths = []
    for index in range(n):
        rally = generate_rally(rng)
        cam = sample_broadcast_camera(rng)
        obs = observe(rally, cam, rng, **observe_kwargs)
        path = directory / f"rally_{index:05d}.npz"
        save_rally(path, rally, cam, obs)
        paths.append(path)
    return paths


def _main():
    parser = argparse.ArgumentParser(description="Generate synthetic tennis rally NPZ files.")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--n", required=True, type=int)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--pix-sigma", type=float, default=0.0)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--false-pos-rate", type=float, default=0.0)
    parser.add_argument("--kp-sigma", type=float, default=0.0)
    parser.add_argument("--hit-time-jitter", type=float, default=0.0, help="Timing jitter in seconds.")
    args = vars(parser.parse_args())
    make_dataset(args.pop("out"), args.pop("n"), args.pop("seed"), **args)


if __name__ == "__main__":
    _main()
