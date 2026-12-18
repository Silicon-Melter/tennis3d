"""End-to-end run of python -m tennis3d.bench on two rallies."""

import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

from tennis3d.court import HALF_LENGTH, SINGLES_HALF_WIDTH
from tennis3d.lift import train
from tennis3d.rally import generate_rally

ROOT = Path(__file__).resolve().parent.parent
SEED, N = 5, 2
COUNTS = ("n", "correct", "close_n", "close_correct")


def true_counts(seed):
    """Scored and close first bounces of the standard-recipe rally (truth does not depend on noise)."""
    rally = generate_rally(np.random.default_rng(seed))
    scored = [e for e in rally.events if e.kind == "bounce" and e.is_in is not None]
    close = [
        e for e in scored
        if min(abs(abs(e.xyz[0]) - SINGLES_HALF_WIDTH), abs(abs(e.xyz[1]) - HALF_LENGTH)) < 0.25
    ]
    return len(scored), len(close)


def test_bench_end_to_end(tmp_path):
    train({"steps": 2, "batch": 2, "workers": 0, "device": "cpu", "d_model": 32,
           "layers": 1, "heads": 2, "out": str(tmp_path / "ckpt")})
    ckpt = tmp_path / "ckpt" / "last.pt"
    assert ckpt.exists()
    out = tmp_path / "out"

    proc = subprocess.run(
        [sys.executable, "-m", "tennis3d.bench", "--ckpt", str(ckpt), "--n", str(N),
         "--seed", str(SEED), "--out", str(out), "--procs", "1", "--conditions", "quick"],
        cwd=ROOT, capture_output=True, text=True, timeout=360,
    )
    assert proc.returncode == 0, proc.stderr[-3000:]

    summary = (out / "summary.md").read_text(encoding="utf-8")
    for method in "BCH":
        assert re.search(rf"^\|\s*{method}\b", summary, re.MULTILINE), summary

    results = json.loads((out / "results.json").read_text(encoding="utf-8"))
    assert list(results) == ["realistic"]
    condition = results["realistic"]
    assert set(condition) == {"B", "C", "H"}
    assert set(condition["H"]["fit_stats"]) == {"guided", "fallback"}

    expected = [true_counts(SEED + i) for i in range(N)]
    for method in "BCH":
        rallies = condition[method]["rallies"]
        assert [r["seed"] for r in rallies] == [SEED + i for i in range(N)]
        for r, (scored, close) in zip(rallies, expected):
            calls = r["call_accuracy"]
            assert calls["n"] == scored
            assert calls["close_n"] == close
            assert 0 <= calls["correct"] <= calls["n"]
            assert 0 <= calls["close_correct"] <= calls["close_n"]
            assert r["seconds"] >= 0
        summed = {k: sum(r["call_accuracy"][k] for r in rallies) for k in COUNTS}
        assert {k: condition[method]["summary"]["call_accuracy"][k] for k in COUNTS} == summed
