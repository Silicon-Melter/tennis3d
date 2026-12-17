"""Smoke tests for scripts/eval_depth.py (fake depth model, CPU) and tennis3d.depth_models."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _env():
    return dict(os.environ, PYTHONPATH=str(ROOT))


@pytest.fixture(scope="module")
def eval_out(tmp_path_factory):
    out = tmp_path_factory.mktemp("eval") / "tmp"
    cmd = [sys.executable, "scripts/eval_depth.py", "--n", "2", "--seed", "0", "--models", "fake",
           "--every", "10", "--out", str(out), "--fake"]
    r = subprocess.run(cmd, cwd=ROOT, env=_env(), capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, f"eval_depth failed:\nSTDOUT:\n{r.stdout[-2000:]}\nSTDERR:\n{r.stderr[-3000:]}"
    return out, r


def _walk(node, labels=(), path=()):
    """Yield (labels, path, number) for numeric leaves. Labels collect keys and string values on the way."""
    if isinstance(node, dict):
        strings = tuple(v for v in node.values() if isinstance(v, str))
        for k, v in node.items():
            yield from _walk(v, labels + strings + (str(k),), path + (str(k),))
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from _walk(v, labels, path + (str(i),))
    elif isinstance(node, (int, float)) and not isinstance(node, bool):
        yield labels, path, float(node)


def _all_strings(node):
    if isinstance(node, dict):
        for k, v in node.items():
            yield str(k)
            yield from _all_strings(v)
    elif isinstance(node, list):
        for v in node:
            yield from _all_strings(v)
    elif isinstance(node, str):
        yield node


def _is_plus(label):
    l = label.lower()
    return l.startswith("a+") or l.startswith("aplus") or l.startswith("a_plus")


def _is_plain_a(label):
    l = label.lower()
    return (l == "a" or re.match(r"^a[-_ ]", l) is not None) and not _is_plus(label)


def test_eval_script_outputs(eval_out):
    out, _ = eval_out
    results = json.loads((out / "results.json").read_text())
    strings = list(_all_strings(results))
    assert "B" in strings or any(s == "B" or s.startswith("B-") or s.startswith("B_") for s in strings), \
        "results.json has no method B entry"
    assert any(_is_plain_a(s) or _is_plus(s) for s in strings), "results.json has no method A variant"
    assert any(_is_plus(s) for s in strings), "results.json has no A+ variant"

    summary = (out / "summary.md").read_text()
    table = [ln for ln in summary.splitlines() if ln.strip().startswith("|")]
    assert len(table) >= 3, "summary.md has no markdown table"
    assert any(re.match(r"^\s*\|?\s*:?-{2,}", ln.replace("|", "|", 1).strip().lstrip("|").strip()) for ln in table), \
        "summary.md table has no separator row"
    assert "B" in summary and "A" in summary

    examples = out / "examples"
    assert examples.is_dir()
    pngs = [p for p in examples.iterdir() if p.is_file() and p.suffix.lower() == ".png"]
    assert pngs, "examples/ must contain PNG files directly (not in subfolders)"
    for p in pngs:
        assert p.read_bytes()[:8] == PNG_MAGIC, f"{p} is not a PNG"


def test_eval_script_prints_summary(eval_out):
    out, r = eval_out
    assert "|" in r.stdout


def test_alignment_reduces_depth_error(eval_out):
    out, _ = eval_out
    results = json.loads((out / "results.json").read_text())
    plain, plus = [], []
    for labels, path, val in _walk(results):
        key = path[-1].lower()
        if not (("depth" in key and "err" in key) and np.isfinite(val)):
            continue
        # the raw-network diagnostic is not a variant
        if any(_is_plus(l) for l in labels):
            plus.append(val)
        elif any(_is_plain_a(l) for l in labels):
            plain.append(val)
    assert plain and plus, (
        "could not find 'depth error' numbers for A and A+ variants in results.json "
        "(expected keys containing 'depth' and 'err', under keys or labels starting 'A' / 'A+')")
    assert np.median(plus) < np.median(plain), (np.median(plus), np.median(plain))


# ---- depth_models -------------------------------------------------------------------------

def test_depth_models_import_is_lazy():
    code = ("import sys, tennis3d.depth_models as m; "
            "assert 'torch' not in sys.modules, 'torch imported at import time'; "
            "assert 'transformers' not in sys.modules, 'transformers imported at import time'; "
            "assert 'da2-metric-outdoor-large' in m.MODELS and 'depthpro' in m.MODELS")
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=_env(), capture_output=True,
                       text=True, timeout=120)
    assert r.returncode == 0, r.stderr


def test_fake_depth_model_predict():
    from tennis3d.depth_models import FakeDepthModel
    img = (np.arange(4 * 6 * 3) % 256).astype(np.uint8).reshape(4, 6, 3)

    def fn(rgb):
        return rgb[..., 0].astype(np.float64) * 0.5 + 1.0

    out = FakeDepthModel(fn).predict(img)
    assert out.dtype == np.float32
    assert out.shape == (4, 6)
    np.testing.assert_allclose(out, fn(img).astype(np.float32))
