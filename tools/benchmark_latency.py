"""Measure feature extraction plus CPU inference on full three-second windows.

uv run python -m tools.benchmark_latency --report eval/results.json
This is independent of early stream verdicts and never tunes the model.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np

from livekit.plugins.backchannel import OnnxScorer


def main(report: Path) -> None:
    """Warm up ten calls, then measure 100 full-history windows on one CPU thread."""
    scorer = OnnxScorer()
    rng = np.random.default_rng(6033)
    audio = rng.integers(-12000, 12000, size=48000, dtype=np.int16)
    for _ in range(10):
        scorer.score(audio, sample_rate=16000)
    wall: list[float] = []
    cpu: list[float] = []
    for _ in range(100):
        started, cpu_started = time.perf_counter(), time.thread_time()
        scorer.score(audio, sample_rate=16000)
        wall.append((time.perf_counter() - started) * 1000)
        cpu.append((time.thread_time() - cpu_started) * 1000)
    payload = json.loads(report.read_text())
    payload["full_window_latency"] = {
        "calls": 100,
        "warmup_calls": 10,
        "audio_seconds": 3,
        "input": "seed=6033 uniform int16 noise; independent of labels and early verdicts",
        "p50_wall_ms": float(np.median(wall)),
        "p95_wall_ms": float(np.percentile(wall, 95)),
        "p95_thread_cpu_ms": float(np.percentile(cpu, 95)),
        "machine": platform.platform(),
        "python": platform.python_version(),
        "includes": "NumPy features and ONNX inference; CPU provider, one intra/inter-op thread",
    }
    report.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload["full_window_latency"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=Path("eval/results.json"))
    main(parser.parse_args().report)
