import numpy as np
import pytest

from tennis3d.camera import Camera
from tennis3d.court import COURT_KEYPOINTS_3D, NET_TOP_POINTS_3D
from tennis3d.observe import Observation, observe
from tennis3d.rally import Event, Rally

W, H = 1280, 720
CAM = Camera.look_at(np.array([0.0, -20.0, 10.0]), np.array([0.0, 0.0, 0.0]), 1000.0, W, H)


def make_rally(n, seed=0, n_hits=2, outside=()):
    rng = np.random.default_rng(seed)
    xyz = np.column_stack([rng.uniform(-3, 3, n), rng.uniform(-5, 5, n), rng.uniform(0.5, 3, n)])
    for i in outside:
        xyz[i] = [200.0, 0.0, 0.5]  # far outside the image
    fps = 50.0
    events = [Event(kind="hit", time=0.1 + 0.37 * k, frame=int((0.1 + 0.37 * k) * fps), xyz=xyz[0], is_in=None)
              for k in range(n_hits)]
    events.append(Event(kind="bounce", time=0.05, frame=2, xyz=xyz[0], is_in=True))
    events.sort(key=lambda e: e.time)
    return Rally(fps=fps, t=np.arange(n) / fps, xyz=xyz, vel=np.zeros((n, 3)), spin=np.zeros((n, 3)),
                 events=events, shot_is_in=[True] * n_hits)


def inside(uv, margin=0.0):
    return (uv[:, 0] >= margin) & (uv[:, 0] <= W - margin) & (uv[:, 1] >= margin) & (uv[:, 1] <= H - margin)


def test_no_noise_exact():
    r = make_rally(300, outside=(5, 77))
    true_uv = CAM.project(r.xyz)
    vis = inside(true_uv)
    assert not vis[5] and not vis[77] and vis.sum() == 298
    o = observe(r, CAM, np.random.default_rng(0))
    assert isinstance(o, Observation)
    np.testing.assert_array_equal(o.uv[vis], true_uv[vis])
    assert np.all(o.conf[vis] == 1.0)
    assert not o.is_false_pos.any()
    assert np.all(np.isnan(o.uv[~vis])) and np.all(o.conf[~vis] == 0)
    np.testing.assert_allclose(o.court_kp_uv, CAM.project(COURT_KEYPOINTS_3D), atol=1e-12)
    np.testing.assert_allclose(o.net_kp_uv, CAM.project(NET_TOP_POINTS_3D), atol=1e-12)
    assert o.court_kp_uv.shape == (14, 2) and o.net_kp_uv.shape == (3, 2)
    np.testing.assert_allclose(o.hit_times, [0.1, 0.47], atol=1e-12)
    assert o.uv.shape == (300, 2) and o.conf.shape == (300,) and o.is_false_pos.shape == (300,)


def test_dropout_fraction():
    r = make_rally(20000, outside=(3,))
    vis = inside(CAM.project(r.xyz))
    o = observe(r, CAM, np.random.default_rng(1), dropout=0.3)
    missing = np.isnan(o.uv[:, 0])
    assert np.array_equal(missing, np.isnan(o.uv[:, 1]))
    assert np.all(o.conf[missing] == 0) and np.all(o.conf[~missing] == 1)
    assert missing[~vis].all()
    frac = missing[vis].mean()
    assert abs(frac - 0.3) <= 0.05
    assert not o.is_false_pos.any()


def test_pixel_noise_std():
    r = make_rally(20000)
    true_uv = CAM.project(r.xyz)
    vis = inside(true_uv, margin=30)
    r.xyz = r.xyz[vis]  # keep frames comfortably inside the image so noise cannot push them out
    r.t = r.t[: vis.sum()]
    r.vel, r.spin = r.vel[vis], r.spin[vis]
    o = observe(r, CAM, np.random.default_rng(2), pix_sigma=2.0)
    res = o.uv - CAM.project(r.xyz)
    ok = np.isfinite(res[:, 0])
    assert ok.mean() > 0.999
    assert abs(res[ok].std() - 2.0) <= 0.2
    assert abs(res[ok, 0].std() - 2.0) <= 0.2 and abs(res[ok, 1].std() - 2.0) <= 0.2
    assert abs(res[ok].mean()) < 0.1


def test_false_positives():
    r = make_rally(20000)
    vis = inside(CAM.project(r.xyz))
    o = observe(r, CAM, np.random.default_rng(3), false_pos_rate=0.2)
    fp = o.is_false_pos
    assert abs(fp[vis].mean() - 0.2) <= 0.05
    assert not fp[~vis].any()
    assert np.all(o.conf[~fp & vis] == 1.0)
    assert np.all((o.conf[fp] >= 0.3) & (o.conf[fp] <= 1.0))
    assert np.all(np.isfinite(o.uv[fp]))
    assert inside(o.uv[fp]).all()
    assert abs(o.uv[fp, 0].mean() - W / 2) < 40 and abs(o.uv[fp, 1].mean() - H / 2) < 25
    np.testing.assert_array_equal(o.uv[~fp & vis], CAM.project(r.xyz)[~fp & vis])


def test_false_positives_only_on_remaining_frames():
    r = make_rally(20000)
    vis = inside(CAM.project(r.xyz))
    o = observe(r, CAM, np.random.default_rng(4), dropout=0.5, false_pos_rate=0.2)
    missing = np.isnan(o.uv[:, 0])
    assert not (o.is_false_pos & missing).any()
    assert abs(missing[vis].mean() - 0.5) <= 0.05
    assert abs(o.is_false_pos[vis].mean() - 0.1) <= 0.03


def test_keypoint_noise():
    r = make_rally(10)
    clean = np.vstack([CAM.project(COURT_KEYPOINTS_3D), CAM.project(NET_TOP_POINTS_3D)])
    res = []
    for s in range(300):
        o = observe(r, CAM, np.random.default_rng(s), kp_sigma=1.5)
        res.append(np.vstack([o.court_kp_uv, o.net_kp_uv]) - clean)
    res = np.array(res)
    assert abs(res.std() - 1.5) <= 0.1
    assert abs(res.mean()) < 0.1


def test_hit_time_jitter():
    r = make_rally(10, n_hits=3000)
    true_hits = np.array([e.time for e in r.events if e.kind == "hit"])
    o = observe(r, CAM, np.random.default_rng(5), hit_time_jitter=0.01)
    assert o.hit_times.shape == true_hits.shape
    res = o.hit_times - true_hits
    assert abs(res.std() - 0.01) <= 0.001
    assert abs(res.mean()) < 0.001


def test_same_seed_identical():
    r = make_rally(500)
    kw = dict(pix_sigma=1.5, dropout=0.2, false_pos_rate=0.1, kp_sigma=1.0, hit_time_jitter=0.02)
    a = observe(r, CAM, np.random.default_rng(9), **kw)
    b = observe(r, CAM, np.random.default_rng(9), **kw)
    c = observe(r, CAM, np.random.default_rng(10), **kw)
    for name in ("uv", "conf", "is_false_pos", "court_kp_uv", "net_kp_uv", "hit_times"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
    assert not np.array_equal(a.uv, c.uv, equal_nan=True)
