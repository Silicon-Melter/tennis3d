"""End to end: rendered video + wav + rough marks -> scripts/run_clip.py -> 3D results."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.io import wavfile

from tennis3d.camera import Camera
from tennis3d.court import COURT_KEYPOINTS_3D, NET_TOP_POINTS_3D
from tennis3d.lift import train
from tennis3d.rally import generate_rally
from tennis3d.render import player_positions, render_background, render_frame

ROOT = Path(__file__).resolve().parents[1]
W, H, FPS, SR = 640, 360, 25.0, 48000


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    import cv2

    root = tmp_path_factory.mktemp("clip")
    cam = Camera.look_at([0.7, -26, 9], [0, -1, 0], 400, W, H)
    rally = generate_rally(np.random.default_rng(3), fps=FPS, n_shots=(2, 2))
    hits = np.array([e.time for e in rally.events if e.kind == "hit"])
    assert len(hits) == 2

    background = render_background(cam)
    feet = player_positions(rally)
    video = root / "clip.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    assert writer.isOpened()
    for i in range(len(rally.t)):
        rgb, _ = render_frame(
            cam, background, rally.xyz[i], rally.vel[i], FPS, (feet[0][i], feet[1][i]),
        )
        writer.write(np.ascontiguousarray(rgb[..., ::-1]))
    writer.release()

    rng = np.random.default_rng(0)
    seconds = len(rally.t) / FPS + 0.5
    audio = 0.005 * rng.normal(size=int(SR * seconds))
    for t in hits:
        i, m = int(round(t * SR)), int(0.003 * SR)
        audio[i:i + m] += 0.6 * rng.normal(size=m) * np.exp(-np.arange(m) / (SR * 0.0008))
    wav = root / "clip.wav"
    wavfile.write(str(wav), SR, (np.clip(audio, -1, 1) * 32767).astype(np.int16))

    krng = np.random.default_rng(5)
    court = cam.project(COURT_KEYPOINTS_3D)
    net = cam.project(NET_TOP_POINTS_3D)
    rough = root / "KP.json"
    rough.write_text(json.dumps({
        "court_kp_uv": (court + krng.uniform(-10, 10, court.shape)).tolist(),
        "net_kp_uv": (net + krng.uniform(-10, 10, net.shape)).tolist(),
    }))

    ckpt = train({"steps": 2, "batch": 2, "workers": 0, "device": "cpu", "d_model": 32,
                  "layers": 1, "heads": 2, "out": str(root / "ckpt")})
    return dict(root=root, video=video, wav=wav, rough=rough, ckpt=Path(ckpt),
                rally=rally, hits=hits, n=len(rally.t))


def _method(results, name):
    return results[name] if name in results else results["methods"][name]


def test_run_clip_end_to_end(clip):
    import cv2

    out = clip["root"] / "out"
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "run_clip.py"),
         "--video", str(clip["video"]), "--wav", str(clip["wav"]),
         "--rough", str(clip["rough"]), "--ckpt", str(clip["ckpt"]),
         "--out", str(out), "--fps", str(FPS)],
        cwd=ROOT, capture_output=True, text=True, timeout=480,
    )
    assert proc.returncode == 0, proc.stderr[-3000:]
    assert proc.stdout.strip()

    for name in ("results.json", "overlay.mp4", "overhead.png", "side.png"):
        assert (out / name).stat().st_size > 0, name

    cap = cv2.VideoCapture(str(out / "overlay.mp4"))
    assert cap.isOpened()
    count = 0
    while cap.read()[0]:
        count += 1
    cap.release()
    assert count == clip["n"]

    results = json.loads((out / "results.json").read_text())
    for key in ("fps", "img_size", "court_kp_uv", "net_kp_uv", "calibration_error_px",
                "line_rms_px", "uv", "conf", "hit_times"):
        assert key in results, key
    assert len(results["court_kp_uv"]) == 14 and len(results["net_kp_uv"]) == 3
    assert list(results["img_size"]) == [W, H]
    assert len(results["uv"]) == clip["n"] == len(results["conf"])
    assert results["calibration_error_px"] < 3

    hit_times = np.asarray(results["hit_times"], float)
    assert len(hit_times) == len(clip["hits"]), hit_times
    assert np.abs(np.sort(hit_times) - clip["hits"]).max() < 0.05

    for name in "BCH":
        method = _method(results, name)
        assert "xyz" in method and "seconds" in method
        assert len(method["xyz"]) == clip["n"]
    for name in "BH":
        method = _method(results, name)
        assert "shots" in method and "bounces" in method
        for shot in method["shots"]:
            for key in ("t_hit", "rms_px", "n_obs", "bounce_xyz"):
                assert key in shot, key
    assert "fit_stats" in _method(results, "H") or "fit_stats" in results

    xyz = np.array(
        [[np.nan] * 3 if p is None else p for p in _method(results, "B")["xyz"]], float,
    )
    valid = np.isfinite(xyz).all(axis=1)
    assert valid.sum() >= 0.5 * clip["n"]
    rmse = np.sqrt(np.mean(np.sum((xyz[valid] - clip["rally"].xyz[valid]) ** 2, axis=1)))
    assert rmse < 0.3, rmse

    for name in "BH":
        for bounce in _method(results, name)["bounces"]:
            assert "xyz" in bounce
            assert isinstance(bounce["is_in"], bool)
            margin = bounce["line_margin_m"]
            assert margin is not None and np.isfinite(margin)
            # Calls allow the ball radius (3.35 cm) past the line, so only clear margins have a sign.
            if abs(margin) > 0.04:
                assert (margin > 0) == bounce["is_in"], bounce
