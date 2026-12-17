"""Train and run method C, the synthetic 2D-to-3D lifting model."""

import logging
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from .camera import Camera
from .lift_data import FEATURES, TARGET_SCALE, make_features, sample_training_rally
from .physics import BALL_RADIUS


logger = logging.getLogger(__name__)


class LiftNet(nn.Module):
    """Lift (B, N, FEATURES) input to (B, N, 3) in metres divided by TARGET_SCALE."""

    def __init__(self, features=FEATURES, d_model=128, layers=4, heads=4, max_len=1024):
        super().__init__()
        self.input_projection = nn.Linear(features, d_model)
        frames = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        frequency = torch.exp(-math.log(10000.0) * torch.arange(0, d_model, 2) / d_model)
        phase = frames * frequency
        encoding = torch.empty(max_len, d_model)
        encoding[:, 0::2] = phase.sin()
        encoding[:, 1::2] = phase[:, :d_model // 2].cos()
        self.register_buffer("position_encoding", encoding, persistent=False)

        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=heads, dim_feedforward=4 * d_model,
            dropout=0.1, batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Linear(d_model, 3)

    def forward(self, x, pad_mask):
        """Predict scaled xyz (B, N, 3), with True marking padding in (B, N)."""
        if x.size(1) > len(self.position_encoding):
            raise ValueError("sequence exceeds the model's maximum length")
        hidden = self.input_projection(x)
        hidden = hidden + self.position_encoding[:x.size(1)].to(hidden.dtype)
        return self.head(self.encoder(hidden, src_key_padding_mask=pad_mask))


def collate(list_of_dicts):
    """Batch N-frame rallies, padding to (B, N_max, ...) with zero targets in metres."""
    batch_size = len(list_of_dicts)
    length = max(len(item["features"]) for item in list_of_dicts)
    batch = {
        "features": torch.zeros(batch_size, length, list_of_dicts[0]["features"].shape[-1], dtype=torch.float32),
        "xyz": torch.zeros(batch_size, length, 3, dtype=torch.float32),
        "valid": torch.zeros(batch_size, length, dtype=torch.bool),
        "is_false_pos": torch.zeros(batch_size, length, dtype=torch.bool),
        "pad_mask": torch.ones(batch_size, length, dtype=torch.bool),
    }
    for row, item in enumerate(list_of_dicts):
        n = len(item["features"])
        for key in ("features", "xyz", "valid", "is_false_pos"):
            if key in item:
                batch[key][row, :n] = torch.as_tensor(item[key])
        batch["pad_mask"][row, :n] = False
    for key in ("K", "R", "t_cam"):
        batch[key] = torch.from_numpy(np.stack([item[key] for item in list_of_dicts])).float()
    batch["img_size"] = torch.as_tensor(np.stack([item["img_size"] for item in list_of_dicts]))
    return batch


def _collate_training(samples):
    batch = collate(samples)
    features = batch["features"]
    # Send frame-varying features through worker shared memory and send the
    # repeated camera and image context only once per rally.
    batch["features"] = features[..., :7].contiguous()
    batch["context"] = features[:, :1, 7:].clone(memory_format=torch.contiguous_format)
    return batch


def _project(xyz, batch):
    camera_xyz = xyz @ batch["R"].to(xyz).transpose(-1, -2) + batch["t_cam"].to(xyz)[:, None]
    homogeneous = camera_xyz @ batch["K"].to(xyz).transpose(-1, -2)
    return homogeneous[..., :2] / homogeneous[..., 2:].clamp_min(1e-3)


def _masked_mean(values, mask):
    return values.masked_fill(~mask, 0).sum() / mask.sum().clamp_min(1)


def _loss_terms(pred, batch):
    with torch.autocast(device_type=pred.device.type, enabled=False):
        dtype = torch.promote_types(batch["xyz"].dtype, torch.float32)
        xyz = batch["xyz"].to(dtype)
        scale = xyz.new_tensor(TARGET_SCALE)
        # Measure the residual in metres while preserving exact zero for scaled truth.
        delta = (pred.to(dtype) - xyz / scale) * scale
        valid = batch["valid"] & ~batch["pad_mask"]
        delta = delta.masked_fill(~valid[..., None], 0)
        truth = xyz.masked_fill(~valid[..., None], 0)
        estimate = truth + delta

        observed = batch["features"][..., 3] > 0
        reproj_mask = valid & observed & ~batch["is_false_pos"]
        l1 = _masked_mean(delta.abs().mean(dim=-1), valid)
        # The inlier mask selects supervised observations. Their clean pixel
        # targets come from simulated truth so detection noise adds no loss floor.
        pixel_error = torch.linalg.vector_norm(_project(estimate, batch) - _project(truth, batch), dim=-1)
        reproj = _masked_mean(pixel_error, reproj_mask) / 100
        ground = _masked_mean((BALL_RADIUS - estimate[..., 2]).relu(), valid)
    return l1, reproj, ground


def lift_loss(pred, batch):
    """Return the loss and float components l1 (m), reproj (100 px), and ground (m).

    Pred is (B, N, 3) in scaled units. Valid, non-padding frames supervise xyz,
    and only genuine observations contribute to reprojection.
    """
    l1, reproj, ground = _loss_terms(pred, batch)
    loss = l1 + 0.1 * reproj + ground
    parts = dict(zip(("l1", "reproj", "ground"), torch.stack((l1, reproj, ground)).detach().tolist()))
    return loss, parts


class RallyStream(IterableDataset):
    """Generate an infinite stream of N-frame samples with independent worker RNGs."""

    def __init__(self, seed, worker_count):
        super().__init__()
        self.seed = seed
        self.worker_seeds = np.random.SeedSequence(seed).spawn(worker_count)

    def __iter__(self):
        worker = get_worker_info()
        if worker is None:
            seed = self.seed
        elif worker.id < len(self.worker_seeds):
            seed = self.worker_seeds[worker.id]
        else:
            seed = np.random.SeedSequence(self.seed, spawn_key=(worker.id,))
        rng = np.random.default_rng(seed)
        while True:
            yield sample_training_rally(rng)


def _move(batch, device):
    moved = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
    if "context" in moved:
        features = moved["features"]
        context = moved.pop("context").expand(-1, features.size(1), -1)
        moved["features"] = torch.cat((features, context.masked_fill(moved["pad_mask"][..., None], 0)), dim=-1)
    return moved


def _make_model(cfg):
    return LiftNet(**{key: cfg[key] for key in ("d_model", "layers", "heads") if key in cfg})


@torch.inference_mode()
def _validate(model, validation, device, use_amp):
    model.eval()
    losses, rmses = [], []
    for cpu_batch in validation:
        batch = _move(cpu_batch, device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            pred = model(batch["features"], batch["pad_mask"])
        l1, reproj, ground = _loss_terms(pred, batch)
        losses.append(((l1 + 0.1 * reproj + ground).item(), len(pred)))

        xyz = batch["xyz"]
        estimate = pred.float() * xyz.new_tensor(TARGET_SCALE)
        valid = batch["valid"] & ~batch["pad_mask"]
        sq_distance = (estimate - xyz).square().sum(dim=-1).masked_fill(~valid, 0)
        rmses.extend((sq_distance.sum(dim=1) / valid.sum(dim=1)).sqrt().tolist())

    model.train()
    return np.average([loss for loss, _ in losses], weights=[n for _, n in losses]), np.median(rmses)


def _save_checkpoint(path, model, cfg, step):
    temporary = path.with_suffix(".tmp")
    torch.save({"model": model.state_dict(), "cfg": cfg, "step": step}, temporary)
    temporary.replace(path)


def train(cfg: dict) -> Path:
    """Train on simulated rallies and return the path to the latest checkpoint."""
    cfg = {
        "batch": 64, "workers": 24, "lr": 3e-4, "seed": 0,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "d_model": 128, "layers": 4, "heads": 4,
        **cfg,
    }
    cfg["out"] = str(cfg["out"])
    cfg["device"] = str(cfg["device"])
    device = torch.device(cfg["device"])
    use_amp = device.type == "cuda"
    steps, workers = cfg["steps"], cfg["workers"]
    if steps < 0:
        raise ValueError("steps must be non-negative")
    path = Path(cfg["out"]) / "last.pt"
    path.parent.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(cfg["seed"])
    stream = RallyStream(cfg["seed"], workers)
    loader = DataLoader(
        stream, batch_size=cfg["batch"], num_workers=workers, collate_fn=_collate_training,
        persistent_workers=workers > 0, pin_memory=use_amp, prefetch_factor=1 if workers else None,
    )
    validation_rng = np.random.default_rng(424242)
    validation = [sample_training_rally(validation_rng, noise="random") for _ in range(200)]
    validation = [
        collate(validation[i:i + cfg["batch"]]) for i in range(0, len(validation), cfg["batch"])
    ]

    model = _make_model(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=0.01)

    def lr_factor(index):
        if index < 1000:
            return (index + 1) / 1000
        fraction = (index - 1000) / max(steps - 1000, 1)
        return 0.5 * (1 + math.cos(math.pi * fraction))

    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    start = time.perf_counter()
    for step, cpu_batch in zip(range(1, steps + 1), loader):
        batch = _move(cpu_batch, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            pred = model(batch["features"], batch["pad_mask"])
        l1, reproj, ground = _loss_terms(pred, batch)
        loss = l1 + 0.1 * reproj + ground
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        schedule.step()

        if step % 200 == 0:
            total, l1_value, reproj_value, ground_value = torch.stack((loss, l1, reproj, ground)).detach().tolist()
            rate = 200 / (time.perf_counter() - start)
            logger.info(
                "step %d loss=%.4f l1=%.4f reproj=%.4f ground=%.4f %.2f steps/s",
                step, total, l1_value, reproj_value, ground_value, rate,
            )
        if step % 2000 == 0:
            _save_checkpoint(path, model, cfg, step)
            val_loss, val_rmse = _validate(model, validation, device, use_amp)
            logger.info("step %d val_loss=%.4f val_median_rmse=%.4f m", step, val_loss, val_rmse)
        if step % 200 == 0:
            start = time.perf_counter()

    if not steps or steps % 2000 != 0:
        _save_checkpoint(path, model, cfg, steps)
    return path


def load(path, device="cpu") -> LiftNet:
    """Load a checkpoint and return its LiftNet on the requested device in eval mode."""
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = _make_model(checkpoint["cfg"]).to(device)
    model.load_state_dict(checkpoint["model"])
    return model.eval()


@torch.inference_mode()
def reconstruct(
    uv, conf, cam_or_kp, fps, events=None, *, img_size=None, net_kp_uv=None, hit_times=None, model,
):
    """Return (N, 3) world positions in metres from image keypoints and audio.

    Detections (N, 2) and court and net keypoints (14, 2) and (3, 2) are in
    pixels. Frames are spaced at 1/fps seconds. Frames before the first hit
    time in seconds are NaN.
    """
    if isinstance(cam_or_kp, Camera):
        raise ValueError("method C requires image keypoints in place of a Camera")
    if img_size is None or net_kp_uv is None:
        raise ValueError("img_size and net_kp_uv are required with court keypoints")

    if hit_times is None:
        hit_times = []
        for event in () if events is None else events:
            if isinstance(event, dict):
                kind, time_s = event["kind"], event["time"]
            else:
                kind, time_s = event.kind, event.time
            if kind == "hit":
                hit_times.append(time_s)

    features = make_features(uv, conf, cam_or_kp, net_kp_uv, hit_times, fps, img_size)
    if not len(features) or not len(hit_times):
        return np.full((len(features), 3), np.nan, dtype=np.float32)
    parameter = next(model.parameters(), None)
    kwargs = {} if parameter is None else {"device": parameter.device, "dtype": parameter.dtype}
    x = torch.as_tensor(features, **kwargs).unsqueeze(0)
    mask = torch.zeros(x.shape[:2], dtype=torch.bool, device=x.device)
    was_training = model.training
    model.eval()
    try:
        pred = model(x, mask)[0].float()
    finally:
        model.train(was_training)
    xyz = (pred * pred.new_tensor(TARGET_SCALE)).cpu().numpy()
    xyz[np.arange(len(xyz)) / fps < np.min(hit_times)] = np.nan
    return xyz
