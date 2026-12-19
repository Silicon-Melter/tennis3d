"""label_onsets: which audio onsets are racket hits, decided by physics (interface tennis-astra-onsets).

Expected values come from the simulator's true events, never from the code under test.
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.io import wavfile

from tennis3d import physics_fit
from tennis3d.camera import Camera, sample_broadcast_camera
from tennis3d.court import COURT_KEYPOINTS_3D, NET_TOP_POINTS_3D
from tennis3d.rally import generate_rally

ROOT = Path(__file__).resolve().parents[1]
JITTER = 0.003
TOL = 0.010
_CACHE = {}


def _build(seed, n_shots, fps):
    """Simulated rally seen by a broadcast camera, with noisy uv and jittered onsets."""
    rng = np.random.default_rng(seed)
    rally = generate_rally(rng, fps=fps, n_shots=n_shots)
    cam = sample_broadcast_camera(np.random.default_rng(seed + 1000))
    uv = cam.project(rally.xyz) + rng.normal(0, 1.0, (len(rally.t), 2))
    gone = rng.random(len(uv)) < 0.10
    uv[gone] = np.nan
    conf = np.where(gone, 0.0, 1.0)

    events = np.array([e.time for e in rally.events])
    kinds = [e.kind for e in rally.events]
    end = rally.t[-1]
    extra = []
    while len(extra) < 2:
        t = rng.uniform(0.2, end - 0.2)
        if np.abs(events - t).min() >= 0.15 and all(abs(t - x) >= 0.15 for x in extra):
            extra.append(t)
    times = np.concatenate([events, extra])
    labels = np.array(kinds + ["noise"] * 2)
    onsets = np.clip(times + rng.uniform(-JITTER, JITTER, len(times)), 0.0, None)
    return dict(rally=rally, cam=cam, uv=uv, conf=conf, onsets=onsets, labels=labels,
                hits=events[np.array(kinds) == "hit"], fps=fps)


def _case(seed, n_shots, fps):
    return _CACHE.setdefault((seed, n_shots, fps), _build(seed, n_shots, fps))


def _label(case, onsets=None):
    onsets = case["onsets"] if onsets is None else onsets
    return physics_fit.label_onsets(case["uv"], case["conf"], case["cam"], case["fps"], onsets)


def _result(seed, n_shots, fps):
    case = _case(seed, n_shots, fps)
    key = ("result", seed, n_shots, fps)
    if key not in _CACHE:
        _CACHE[key] = np.asarray(_label(case), float)
    return case, _CACHE[key]


@pytest.mark.parametrize("fps", [25.0, 50.0])
@pytest.mark.parametrize("seed", [11, 12, 13])
def test_hits_found_and_bounces_rejected(seed, fps):
    case, got = _result(seed, (3, 5), fps)
    onsets, labels = case["onsets"], case["labels"]
    assert np.all(np.diff(got) >= 0)
    for value in got:
        assert value in onsets
    for hit in case["hits"][1:]:
        assert np.abs(got - hit).min() < TOL, (hit, got)
    for value in got:
        index = int(np.flatnonzero(onsets == value)[0])
        assert labels[index] in ("hit",), (labels[index], value, got)


def test_order_invariant():
    case, got = _result(11, (3, 5), 50.0)
    shuffled = np.random.default_rng(0).permutation(case["onsets"])
    assert not np.array_equal(shuffled, case["onsets"])
    again = np.asarray(_label(case, shuffled), float)
    assert np.array_equal(again, got)


def test_deterministic():
    case, got = _result(12, (3, 5), 25.0)
    assert np.array_equal(np.asarray(_label(case), float), got)


def test_empty_onsets_gives_empty():
    case = _case(11, (3, 5), 50.0)
    out = physics_fit.label_onsets(
        case["uv"], case["conf"], case["cam"], case["fps"], np.empty(0),
    )
    assert len(out) == 0


def test_all_nan_uv_gives_empty():
    case = _case(11, (3, 5), 50.0)
    uv = np.full_like(case["uv"], np.nan)
    out = physics_fit.label_onsets(
        uv, np.zeros(len(uv)), case["cam"], case["fps"], case["onsets"],
    )
    assert len(out) == 0


@pytest.mark.parametrize("seed", [21, 22, 23])
def test_near_bounce_not_a_hit_in_a_pair_of_shots(seed):
    """Far hit, near bounce, near hit, far bounce; the image row is lowest at the near bounce."""
    fps = 50.0
    rng = np.random.default_rng(seed)
    rally = generate_rally(rng, fps=fps, n_shots=(3, 3))
    cam = sample_broadcast_camera(np.random.default_rng(seed + 1000))
    far_hit, near_bounce, near_hit, far_bounce = rally.events[2:6]
    assert [far_hit.kind, near_bounce.kind, near_hit.kind, far_bounce.kind] == [
        "hit", "bounce", "hit", "bounce"]
    assert far_hit.xyz[1] > 0 and near_bounce.xyz[1] < 0

    start = far_hit.frame
    xyz = rally.xyz[start:]
    uv = cam.project(xyz) + rng.normal(0, 1.0, (len(xyz), 2))
    gone = rng.random(len(uv)) < 0.10
    uv[gone] = np.nan
    conf = np.where(gone, 0.0, 1.0)
    shift = start / fps
    truth = np.array([e.time for e in (far_hit, near_bounce, near_hit, far_bounce)]) - shift
    onsets = np.clip(truth + rng.uniform(-JITTER, JITTER, 4), 0.0, None)

    got = np.asarray(physics_fit.label_onsets(uv, conf, cam, fps, onsets), float)
    for value in got:
        assert value in onsets
    assert np.abs(got - onsets[2]).min() < TOL, got  # the near hit is found
    assert not np.any(np.abs(got - onsets[1]) < 1e-9), got  # the near bounce is not
    assert not np.any(np.abs(got - onsets[3]) < 1e-9), got  # nor the far bounce


# ---- end to end -------------------------------------------------------------------------------

W, H, FPS, SR = 640, 360, 25.0, 48000


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    import cv2

    from tennis3d.lift import train
    from tennis3d.render import player_positions, render_background, render_frame

    root = tmp_path_factory.mktemp("labelclip")
    cam = Camera.look_at([0.7, -26, 9], [0, -1, 0], 400, W, H)
    for seed in range(3, 60):
        rally = generate_rally(np.random.default_rng(seed), fps=FPS, n_shots=(3, 3))
        times = np.array([e.time for e in rally.events])
        if len(rally.events) >= 6 and np.diff(times).min() > 0.45:
            break
    else:
        pytest.fail("no rally with well separated events")
    hits = np.array([e.time for e in rally.events if e.kind == "hit"])
    bounces = np.array([e.time for e in rally.events if e.kind == "bounce"])
    assert len(hits) == 3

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
    for t in np.concatenate([hits, bounces]):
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
                hits=hits, bounces=bounces)


def _run(clip, name, *extra):
    out = clip["root"] / name
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "run_clip.py"),
         "--video", str(clip["video"]), "--wav", str(clip["wav"]),
         "--rough", str(clip["rough"]), "--ckpt", str(clip["ckpt"]),
         "--out", str(out), "--fps", str(FPS), *extra],
        cwd=ROOT, capture_output=True, text=True, timeout=600,
    )
    assert proc.returncode == 0, proc.stderr[-3000:]
    return json.loads((out / "results.json").read_text()), proc.stdout


def _near(times, targets, tol):
    return np.array([len(times) and np.abs(times - t).min() < tol for t in targets], bool)


def test_run_clip_labels_hits_not_bounces(clip):
    results, stdout = _run(clip, "default")
    got = np.asarray(results["hit_times"], float)
    # Every true hit after the first is there; no bounce is.
    assert _near(got, clip["hits"][1:], 0.05).all(), (got, clip["hits"])
    assert not _near(got, clip["bounces"], 0.05).any(), (got, clip["bounces"])
    assert len(got) <= len(clip["hits"])
    assert "onsets" in results and len(results["onsets"]) >= len(clip["hits"]) + len(clip["bounces"])
    assert "other" in stdout and "hit" in stdout


def test_run_clip_audio_hits_keeps_bounces(clip):
    results, _ = _run(clip, "audio", "--audio-hits")
    got = np.asarray(results["hit_times"], float)
    assert _near(got, clip["bounces"], 0.05).all(), (got, clip["bounces"])
    assert _near(got, clip["hits"][1:], 0.05).all(), (got, clip["hits"])
