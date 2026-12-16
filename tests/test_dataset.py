import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tennis3d.camera import sample_broadcast_camera
from tennis3d.dataset import load_rally, make_dataset, save_rally
from tennis3d.observe import observe
from tennis3d.rally import generate_rally

KEYS = {"t", "xyz_gt", "uv_gt", "uv_obs", "conf", "is_false_pos", "visible", "event_kind", "event_time",
        "event_frame", "event_xyz", "event_is_in", "K", "R", "t_cam", "fps", "img_size", "court_kp_uv",
        "net_kp_uv", "hit_times"}
ROOT = Path(__file__).resolve().parent.parent


def eq(a, b):
    np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


def test_save_load_roundtrip(tmp_path):
    rally = generate_rally(np.random.default_rng(11))
    cam = sample_broadcast_camera(np.random.default_rng(12))
    obs = observe(rally, cam, np.random.default_rng(13), pix_sigma=1.0, dropout=0.2, false_pos_rate=0.05,
                  kp_sigma=0.5, hit_time_jitter=0.01)
    path = tmp_path / "r.npz"
    save_rally(path, rally, cam, obs)
    with np.load(path, allow_pickle=False) as z:  # must not need pickles
        assert set(z.files) == KEYS
    d = load_rally(path)
    assert set(d.keys()) == KEYS

    n = len(rally.t)
    eq(d["t"], rally.t)
    eq(d["xyz_gt"], rally.xyz)
    uv = cam.project(rally.xyz)
    eq(d["uv_gt"], uv)
    eq(d["uv_obs"], obs.uv)
    eq(d["conf"], obs.conf)
    eq(d["is_false_pos"], obs.is_false_pos)
    vis = (uv[:, 0] >= 0) & (uv[:, 0] <= cam.width) & (uv[:, 1] >= 0) & (uv[:, 1] <= cam.height)
    eq(np.asarray(d["visible"]).astype(bool), vis)
    assert d["uv_obs"].shape == (n, 2)

    ev = rally.events
    assert [str(k) for k in d["event_kind"]] == [e.kind for e in ev]
    assert np.asarray(d["event_kind"]).dtype.kind == "U"
    eq(d["event_time"], [e.time for e in ev])
    eq(d["event_frame"], [e.frame for e in ev])
    eq(d["event_xyz"], np.array([e.xyz for e in ev]))
    eq(d["event_is_in"], [-1 if e.is_in is None else int(e.is_in) for e in ev])
    eq(d["K"], cam.K)
    eq(d["R"], cam.R)
    eq(d["t_cam"], cam.t)
    assert float(d["fps"]) == rally.fps
    eq(d["img_size"], [cam.width, cam.height])
    eq(d["court_kp_uv"], obs.court_kp_uv)
    eq(d["net_kp_uv"], obs.net_kp_uv)
    eq(d["hit_times"], obs.hit_times)


def _load_all(paths):
    return [load_rally(p) for p in paths]


def test_make_dataset_files_and_determinism(tmp_path):
    a, b, c = tmp_path / "a", tmp_path / "b", tmp_path / "c"
    for p in (a, b, c):
        p.mkdir()
    pa = make_dataset(a, 4, 21, pix_sigma=1.0, dropout=0.1)
    pb = make_dataset(b, 4, 21, pix_sigma=1.0, dropout=0.1)
    pc = make_dataset(c, 4, 22, pix_sigma=1.0, dropout=0.1)
    assert [Path(p).name for p in pa] == [f"rally_{i:05d}.npz" for i in range(4)]
    assert all(Path(p).exists() for p in pa)
    assert sorted(x.name for x in a.iterdir()) == [f"rally_{i:05d}.npz" for i in range(4)]
    for x, y in zip(_load_all(pa), _load_all(pb)):
        assert set(x) == KEYS
        for k in KEYS:
            np.testing.assert_array_equal(x[k], y[k])
    ks = [d["K"] for d in _load_all(pa)]
    assert any(not np.array_equal(ks[0], k) for k in ks[1:])  # one camera per rally
    d0, e0 = _load_all(pa)[0], _load_all(pc)[0]
    assert not (np.array_equal(d0["K"], e0["K"]) and np.array_equal(d0["xyz_gt"], e0["xyz_gt"]))


def test_cli(tmp_path):
    out = tmp_path / "cli"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    res = subprocess.run([sys.executable, "-m", "tennis3d.dataset", "--out", str(out), "--n", "2", "--seed", "3",
                          "--pix-sigma", "1.0", "--dropout", "0.1"],
                         cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
    assert res.returncode == 0, res.stderr
    files = sorted(out.glob("rally_*.npz"))
    assert [f.name for f in files] == ["rally_00000.npz", "rally_00001.npz"]
    assert set(load_rally(files[0]).keys()) == KEYS
