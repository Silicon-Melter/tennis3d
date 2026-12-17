import itertools
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from tennis3d.camera import sample_broadcast_camera
from tennis3d.lift import LiftNet, RallyStream, collate, lift_loss, load, reconstruct, train
from tennis3d.lift_data import FEATURES, TARGET_SCALE, sample_training_rally
from tennis3d.observe import observe
from tennis3d.rally import generate_rally

ROOT = Path(__file__).resolve().parent.parent


def _batch(n, seed=0, noise="none"):
    rng = np.random.default_rng(seed)
    return collate([sample_training_rally(rng, noise=noise) for _ in range(n)])


def _f64(batch):
    return {k: (v.double() if torch.is_tensor(v) and v.is_floating_point() else v)
            for k, v in batch.items()}


def test_liftnet_shape_and_params():
    torch.manual_seed(0)
    net = LiftNet().eval()
    x = torch.randn(3, 17, FEATURES)
    out = net(x, torch.zeros(3, 17, dtype=torch.bool))
    assert out.shape == (3, 17, 3)
    n = sum(p.numel() for p in net.parameters())
    assert 0.5e6 <= n <= 2e6, n


def test_padding_does_not_change_real_frames():
    torch.manual_seed(1)
    net = LiftNet(d_model=32, layers=2, heads=4).eval()
    xa = torch.randn(1, 20, FEATURES)
    xb = torch.randn(1, 30, FEATURES)
    padded = torch.cat((xa, 50 * torch.randn(1, 10, FEATURES)), dim=1)  # garbage in the pads
    x = torch.cat((padded, xb), dim=0)
    mask = torch.zeros(2, 30, dtype=torch.bool)
    mask[0, 20:] = True
    with torch.no_grad():
        alone = net(xa, torch.zeros(1, 20, dtype=torch.bool))
        batched = net(x, mask)
    assert torch.allclose(alone[0], batched[0, :20], atol=1e-5)


def test_collate_pads():
    rng = np.random.default_rng(3)
    items = [sample_training_rally(rng, noise="none") for _ in range(3)]
    batch = collate(items)
    lengths = [len(i["features"]) for i in items]
    n = max(lengths)
    assert batch["features"].shape == (3, n, FEATURES)
    assert batch["xyz"].shape == (3, n, 3)
    for i, length in enumerate(lengths):
        assert not batch["pad_mask"][i, :length].any()
        assert batch["pad_mask"][i, length:].all()


def test_loss_zero_on_truth_and_grows():
    batch = _f64(_batch(3, seed=2))
    scale = torch.tensor(TARGET_SCALE, dtype=torch.float64)
    pred = batch["xyz"] / scale
    loss, parts = lift_loss(pred, batch)
    assert isinstance(parts, dict) and parts
    assert all(isinstance(float(v), float) for v in parts.values())
    assert abs(float(loss)) < 1e-7
    previous = 0.0
    for eps in (0.01, 0.05, 0.2):
        shifted = pred + torch.tensor([eps, -eps, eps], dtype=torch.float64)
        value = float(lift_loss(shifted, batch)[0])
        assert value > previous
        previous = value


def test_loss_ignores_pad_and_invalid():
    batch = _f64(_batch(3, seed=4))
    scale = torch.tensor(TARGET_SCALE, dtype=torch.float64)
    pred = batch["xyz"] / scale + 0.03
    ignored = batch["pad_mask"].bool() | ~batch["valid"].bool()
    assert ignored.any()
    base = float(lift_loss(pred, batch)[0])
    changed = pred.clone()
    changed[ignored] += torch.tensor([0.4, -0.3, 0.2], dtype=torch.float64)
    assert float(lift_loss(changed, batch)[0]) == pytest.approx(base, abs=1e-9)


def _stream_items(seed, k=3):
    items = list(itertools.islice(iter(RallyStream(seed, 1)), k))
    return [np.asarray(i["features"]) for i in items]


def test_rally_stream_reproducible():
    a, b, c = _stream_items(5), _stream_items(5), _stream_items(6)
    assert len(a) == 3
    for x, y in zip(a, b):
        assert np.array_equal(x, y)
    assert any(x.shape != z.shape or not np.array_equal(x, z) for x, z in zip(a, c))


def _median_err(net, batch):
    net.eval()
    with torch.no_grad():
        pred = net(batch["features"], batch["pad_mask"]) * torch.tensor(TARGET_SCALE)
    keep = batch["valid"].bool() & ~batch["pad_mask"].bool()
    return float((pred - batch["xyz"]).norm(dim=-1)[keep].median())


def test_overfit_small_batch():
    torch.manual_seed(0)
    batch = _batch(16, seed=11, noise="none")
    net = LiftNet(d_model=64, layers=2, heads=4)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    start = _median_err(net, batch)
    for _ in range(400):
        net.train()
        loss, _ = lift_loss(net(batch["features"], batch["pad_mask"]), batch)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
    end = _median_err(net, batch)
    assert end < 0.5, (start, end)
    assert end < 0.1 * start, (start, end)


def test_train_and_load(tmp_path):
    cfg = {"steps": 5, "batch": 4, "workers": 0, "lr": 3e-4, "out": str(tmp_path),
           "seed": 0, "device": "cpu", "d_model": 32, "layers": 1, "heads": 2}
    train(cfg)
    ckpt_path = tmp_path / "last.pt"
    assert ckpt_path.exists()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert {"model", "cfg", "step"} <= set(ckpt)
    assert ckpt["step"] == 5
    ref = LiftNet(d_model=32, layers=1, heads=2)
    ref.load_state_dict(ckpt["model"])
    ref.eval()
    model = load(str(ckpt_path)).eval()
    x = torch.randn(2, 12, FEATURES)
    mask = torch.zeros(2, 12, dtype=torch.bool)
    mask[1, 9:] = True
    with torch.no_grad():
        assert torch.allclose(model(x, mask)[~mask], ref(x, mask)[~mask], atol=1e-6)


@pytest.fixture(scope="module")
def scene():
    rng = np.random.default_rng(3)
    rally = generate_rally(rng)
    cam = sample_broadcast_camera(rng)
    obs = observe(rally, cam, rng, pix_sigma=1.0, dropout=0.1, hit_time_jitter=0.005, kp_sigma=1.0)
    return rally, cam, obs


def _call(scene, cam_or_kp, hits=None):
    rally, cam, obs = scene
    torch.manual_seed(0)
    model = LiftNet(d_model=32, layers=1, heads=2).eval()
    return reconstruct(
        obs.uv, obs.conf, cam_or_kp, rally.fps, img_size=(cam.width, cam.height),
        net_kp_uv=obs.net_kp_uv, hit_times=obs.hit_times if hits is None else hits, model=model,
    )


def test_reconstruct_refuses_camera(scene):
    with pytest.raises(ValueError):
        _call(scene, scene[1])


def test_reconstruct_keypoints_nan_before_first_hit(scene):
    rally, _, obs = scene
    assert len(obs.hit_times) >= 2
    hits = obs.hit_times[1:]   # make the first hit late, so there are frames before it
    out = _call(scene, obs.court_kp_uv, hits)
    n = len(obs.uv)
    assert out.shape == (n, 3)
    times = np.arange(n) / rally.fps
    before = times < hits[0] - 1.5 / rally.fps
    after = times > hits[0] + 1.5 / rally.fps
    assert before.any() and after.any()
    assert np.isnan(out[before]).all()
    assert np.isfinite(out[after]).all()


def _run(args, timeout):
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    return subprocess.run([sys.executable, *args], cwd=ROOT, env=env, capture_output=True,
                          text=True, timeout=timeout)


def test_scripts_train_then_eval(tmp_path):
    out, out2 = tmp_path / "tmp", tmp_path / "tmp2"
    r = _run(["scripts/train_lift.py", "--steps", "3", "--batch", "2", "--workers", "0",
              "--out", str(out), "--device", "cpu"], 300)
    assert r.returncode == 0, r.stderr[-2000:]
    assert (out / "last.pt").exists()
    r = _run(["scripts/eval_lift.py", "--ckpt", str(out / "last.pt"), "--n", "2", "--seed", "1",
              "--out", str(out2)], 300)
    assert r.returncode == 0, r.stderr[-2000:]
    assert (out2 / "summary.md").exists()
