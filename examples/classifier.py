"""Credential-free before/after replay using the bundled trained CPU model.

Run: uv run python examples/classifier.py
Uses held-out synthetic voices; the full report additionally includes natural read speech.
"""

from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path

from backchannel_eval.baselines import GateBaseline
from backchannel_eval.dataset import build, load_manifest
from backchannel_eval.replay import replay
from livekit.plugins.backchannel import LocalInterruptionDetector, OnnxScorer


async def main() -> None:
    """Compare duration-gated VAD with actual stream verdicts for each language."""
    with tempfile.TemporaryDirectory(prefix="bc-demo-") as directory:
        manifest = build(Path(directory), split="test")
        clips = [
            clip
            for clip in load_manifest(manifest)
            if clip.clip.endswith(("backchannel-3.wav", "interruption-0.wav"))
        ]
        async with LocalInterruptionDetector(scorer=OnnxScorer()) as detector:
            for clip in clips:
                before = GateBaseline().predict(clip)
                after = await replay(detector, clip, manifest.parent)
                print(
                    f"{clip.language} {clip.label}: VAD={before.is_interruption}, ONNX={after.is_interruption}"
                )


if __name__ == "__main__":
    asyncio.run(main())
