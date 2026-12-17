"""Monocular metric-depth networks behind one interface. torch/transformers are imported lazily."""

import inspect

import numpy as np

MODELS = {
    "da2-metric-outdoor-large": "depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf",
    "depthpro": "apple/DepthPro-hf",
}


class FakeDepthModel:
    """Wrap fn(rgb uint8 (H,W,3)) -> depth (H,W) with the DepthModel.predict interface."""

    def __init__(self, fn):
        self.fn = fn

    def predict(self, rgb, focal_px=None) -> np.ndarray:
        return np.asarray(self.fn(rgb), dtype=np.float32)


class DepthModel:
    """A Hugging Face depth-estimation network returning metric camera-Z depth in metres.

    Depth Pro estimates its own focal length: the transformers model forward takes no focal
    length. If the processor's post-processing accepts a focal-length argument, predict() passes
    the true one (focal_px, pixels); otherwise it is ignored.
    """

    def __init__(self, name, processor, model, device, fp16):
        self.name, self.processor, self.model = name, processor, model
        self.device, self.fp16 = device, fp16

    def predict(self, rgb, focal_px=None) -> np.ndarray:
        """Return float32 (H,W) metric depth in metres, bilinearly resized to the input size."""
        import torch

        rgb = np.ascontiguousarray(rgb)
        height, width = rgb.shape[:2]
        with torch.inference_mode():
            inputs = self.processor(images=rgb, return_tensors="pt")
            dtype = torch.float16 if self.fp16 else torch.float32
            inputs = {
                k: (v.to(self.device, dtype) if v.is_floating_point() else v.to(self.device))
                for k, v in inputs.items()
            }
            outputs = self.model(**inputs)
            post = getattr(self.processor, "post_process_depth_estimation", None)
            depth = None
            if post is not None:
                kwargs = {"target_sizes": [(height, width)]}
                if focal_px is not None:
                    for key in inspect.signature(post).parameters:
                        if "focal" in key:
                            kwargs[key] = focal_px
                            break
                result = post(outputs, **kwargs)[0]
                depth = result["predicted_depth"]
            if depth is None or tuple(depth.shape[-2:]) != (height, width):
                raw = outputs.predicted_depth if depth is None else depth
                depth = torch.nn.functional.interpolate(
                    raw[:, None].float() if raw.ndim == 3 else raw.float(),
                    size=(height, width), mode="bilinear", align_corners=False,
                )[0, 0]
            return depth.float().cpu().numpy().astype(np.float32)


def load_model(name, device="cuda", fp16=True) -> DepthModel:
    """Load a model from MODELS by short name onto device, in fp16 if requested."""
    import torch
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    if name not in MODELS:
        raise KeyError(f"unknown model {name!r}; choose from {sorted(MODELS)}")
    repo = MODELS[name]
    processor = AutoImageProcessor.from_pretrained(repo)
    model = AutoModelForDepthEstimation.from_pretrained(
        repo, torch_dtype=torch.float16 if fp16 else torch.float32,
    )
    model = model.to(device).eval()
    return DepthModel(name, processor, model, device, fp16)
