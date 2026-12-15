"""Build or benchmark the credential-free, bundled telephony overlap fixtures."""

from __future__ import annotations

import argparse
import asyncio
import importlib
import json
import platform
import sys
import tempfile
import time
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from typing import cast

import numpy as np
import numpy.typing as npt

from livekit.plugins.backchannel import (
    DurationEnergyScorer,
    LocalInterruptionDetector,
    OnnxScorer,
    Scorer,
)

from .baselines import GateBaseline
from .dataset import DEFAULT_SEED, build, digest, load_manifest
from .metrics import Metrics, format_table, summarize
from .replay import Detector, replay


class TimedScorer:
    """Measure complete scoring calls inside the executor, including feature extraction."""

    def __init__(self, scorer: Scorer) -> None:
        self.scorer = scorer
        self.wall_ms: list[float] = []
        self.cpu_ms: list[float] = []

    def score(self, audio: npt.NDArray[np.int16], *, sample_rate: int) -> npt.NDArray[np.float32]:
        wall, cpu = time.perf_counter(), time.thread_time()
        result = self.scorer.score(audio, sample_rate=sample_rate)
        self.wall_ms.append((time.perf_counter() - wall) * 1000)
        self.cpu_ms.append((time.thread_time() - cpu) * 1000)
        return result


def builtin_metadata(name: str) -> dict[str, object] | None:
    """Identify the exact built-in scorer and SDK used for a recorded run."""
    if name not in ("onnx", "heuristic"):
        return None
    from livekit.plugins.backchannel.features import MODELS

    return {
        "livekit_agents": version("livekit-agents"),
        "onnxruntime": version("onnxruntime"),
        "numpy": np.__version__,
        "threshold": 0.5,
        "min_interruption_duration": 0.05,
        "max_audio_duration": 3.0,
        "audio_prefix_duration": 1.0,
        "detection_interval": 0.1,
        "model_sha256": digest(MODELS / "classifier.onnx") if name == "onnx" else None,
        "provenance_sha256": digest(MODELS / "provenance.json") if name == "onnx" else None,
    }


async def evaluate(args: argparse.Namespace) -> list[Metrics]:
    """Run all gate baselines and the selected stream detector on the same clips."""
    manifest = Path(args.manifest)
    clips = load_manifest(manifest)
    rows: list[Metrics] = []
    baselines = {
        "vad": GateBaseline(args.min_interruption_duration),
        "vad-words": GateBaseline(args.min_interruption_duration, args.min_interruption_words),
        "phrase-list": GateBaseline(args.min_interruption_duration, 1, phrase_filter=True),
    }
    for name, baseline in baselines.items():
        rows.extend(summarize(name, [(clip, baseline.predict(clip)) for clip in clips]))
    timing: TimedScorer | None = None
    if args.detector in ("heuristic", "onnx"):
        timing = TimedScorer(OnnxScorer() if args.detector == "onnx" else DurationEnergyScorer())
        detector: Detector = LocalInterruptionDetector(scorer=timing)
    else:
        module, separator, factory = args.detector.partition(":")
        if not separator:
            raise ValueError("--detector must be heuristic, onnx or module:factory")
        detector = cast(Detector, getattr(importlib.import_module(module), factory)())
    try:
        results = []
        for index, clip in enumerate(clips, 1):
            print(f"Replaying {index}/{len(clips)}: {clip.clip}", file=sys.stderr)
            results.append((clip, await replay(detector, clip, manifest.parent)))
        rows.extend(summarize(args.detector, results))
    finally:
        await detector.aclose()
    if args.json_output:
        payload = {
            "schema_version": 2,
            "detector_metadata": builtin_metadata(args.detector),
            "split": sorted({clip.split for clip in clips}),
            "limitations": "Natural read-speech interruptions; synthetic acknowledgments. Oracle STT baselines. No conversational accuracy claim.",
            "machine": {
                "platform": platform.platform(),
                "processor": platform.machine(),
                "python": platform.python_version(),
            },
            "scoring_latency": {
                "calls": len(timing.wall_ms),
                "p50_wall_ms": float(np.median(timing.wall_ms)),
                "p95_wall_ms": float(np.percentile(timing.wall_ms, 95)),
                "p95_thread_cpu_ms": float(np.percentile(timing.cpu_ms, 95)),
                "includes": "feature extraction and inference, one ONNX intra/inter-op thread, variable windows up to 3s",
            }
            if timing is not None and timing.wall_ms
            else None,
            "manifest_sha256": digest(manifest),
            "detector": args.detector,
            "baseline_options": {
                "min_interruption_duration": args.min_interruption_duration,
                "min_interruption_words": args.min_interruption_words,
                "phrase_min_words": 1,
                "transcripts": "oracle final-only, at speech_end + 100ms",
            },
            "delay_clock": "realtime wall clock for streams; annotated clock for gate simulations",
            "metrics": [asdict(row) for row in rows],
            "predictions": [
                {
                    "clip": clip.clip,
                    "language": clip.language,
                    "label": clip.label,
                    "is_interruption": verdict.is_interruption,
                    "delay_seconds": verdict.delay,
                }
                for clip, verdict in results
            ],
        }
        Path(args.json_output).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return rows


def main() -> None:
    """Entry point for python -m backchannel_eval."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    builder = commands.add_parser("build", help="rebuild fixtures offline from checked sources")
    builder.add_argument("--output", type=Path, default=Path("eval/generated"))
    builder.add_argument("--seed", type=int, default=DEFAULT_SEED)
    builder.add_argument("--split", choices=("legacy", "train", "dev", "test"), default="legacy")
    run = commands.add_parser("run", help="compare baselines and a real-time stream detector")
    run.add_argument("--manifest", type=Path)
    run.add_argument("--split", choices=("legacy", "train", "dev", "test"), default="test")
    run.add_argument(
        "--detector", default="onnx", help="onnx, heuristic or importable module:factory"
    )
    run.add_argument("--min-interruption-duration", type=float, default=0.5)
    run.add_argument("--min-interruption-words", type=int, default=2)
    run.add_argument("--json-output", type=Path)
    args = parser.parse_args()
    if args.command == "build":
        print(build(args.output, seed=args.seed, split=args.split))
    else:
        print(
            "Fixture benchmark: annotated VAD, oracle final STT; not a production accuracy estimate."
        )
        with tempfile.TemporaryDirectory(prefix="backchannel-eval-") as directory:
            if args.manifest is None:
                args.manifest = build(Path(directory), split=args.split)
            print(format_table(asyncio.run(evaluate(args))))


if __name__ == "__main__":
    main()
