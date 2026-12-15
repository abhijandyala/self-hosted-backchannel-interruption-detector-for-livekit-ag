"""Build or benchmark the credential-free, bundled telephony overlap fixtures."""

from __future__ import annotations

import argparse
import asyncio
import importlib
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import cast

from livekit.plugins.backchannel import LocalInterruptionDetector

from .baselines import GateBaseline
from .dataset import DATA, DEFAULT_SEED, build, digest, load_manifest
from .metrics import Metrics, format_table, summarize
from .replay import Detector, replay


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
    if args.detector == "heuristic":
        detector: Detector = LocalInterruptionDetector()
    else:
        module, separator, factory = args.detector.partition(":")
        if not separator:
            raise ValueError("--detector must be heuristic or module:factory")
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
            "schema_version": 1,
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
    run = commands.add_parser("run", help="compare baselines and a real-time stream detector")
    run.add_argument("--manifest", type=Path, default=DATA / "manifest.jsonl")
    run.add_argument(
        "--detector", default="heuristic", help="heuristic or importable module:factory"
    )
    run.add_argument("--min-interruption-duration", type=float, default=0.5)
    run.add_argument("--min-interruption-words", type=int, default=2)
    run.add_argument("--json-output", type=Path)
    args = parser.parse_args()
    if args.command == "build":
        print(build(args.output, seed=args.seed))
    else:
        print(
            "Fixture benchmark: annotated VAD, oracle final STT; not a production accuracy estimate."
        )
        print(format_table(asyncio.run(evaluate(args))))


if __name__ == "__main__":
    main()
