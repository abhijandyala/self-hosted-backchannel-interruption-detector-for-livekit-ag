"""Real-time replay into the SDK's actual interruption stream contract."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Protocol

from livekit import rtc
from livekit.agents.inference.interruption import (
    InterruptionStreamBase,
    _AgentSpeechEndedSentinel,
    _AgentSpeechStartedSentinel,
    _OverlapSpeechEndedSentinel,
    _OverlapSpeechStartedSentinel,
)

from .audio import read_wav, resample
from .baselines import Verdict
from .dataset import Clip, safe_path


class Detector(Protocol):
    """Any owned SDK-compatible detector, local or remote, usable by the harness."""

    def stream(self) -> InterruptionStreamBase:
        """Create a fresh stream for an independent clip."""
        ...

    async def aclose(self) -> None:
        """Release resources after the complete evaluation."""
        ...


async def replay(detector: Detector, clip: Clip, root: Path) -> Verdict:
    """Pace 20 ms frames in real time, including 100 ms VAD onset recognition lag.

    Prefix frames already include 100 ms of speech when the overlap-start sentinel
    arrives, matching AudioRecognition's speech_duration field. Wall-clock detection
    delay includes scheduling and worker time. End boundaries are never held back
    waiting for a model verdict. An exception fails evaluation rather than counting
    a broken detector as a successful backchannel classification.
    """
    audio, rate = read_wav(safe_path(root, clip.clip))
    audio = resample(audio, rate, 16000)
    stream = detector.stream()
    origin = time.monotonic()
    verdict = Verdict(False, None)

    async def consume() -> None:
        nonlocal verdict
        async for event in stream:
            if event.agent_ended:
                raise ValueError("agent ended unexpectedly in a labeled overlap")
            if event.is_interruption and not verdict.is_interruption:
                verdict = Verdict(True, max(0, time.monotonic() - origin - clip.speech_onset))

    consumer = asyncio.create_task(consume())
    started = ended = False
    try:
        stream.push_frame(_AgentSpeechStartedSentinel())
        for offset in range(0, len(audio), 320):
            part = audio[offset : offset + 320]
            audio_time = (offset + len(part)) / 16000
            await asyncio.sleep(max(0, origin + offset / 16000 - time.monotonic()))
            if consumer.done():
                await consumer  # propagate failures immediately
            # Sentinels precede the first frame after the corresponding boundary.
            if not started and offset / 16000 >= clip.speech_onset + 0.1 - 1e-9:
                started = True
                stream.push_frame(
                    _OverlapSpeechStartedSentinel(
                        speech_duration=offset / 16000 - clip.speech_onset,
                        started_at=time.time() - (offset / 16000 - clip.speech_onset),
                    )
                )
            if not ended and offset / 16000 >= clip.speech_end - 1e-9:
                ended = True
                stream.push_frame(_OverlapSpeechEndedSentinel(ended_at=time.time()))
            await asyncio.sleep(max(0, origin + audio_time - time.monotonic()))
            if consumer.done():
                await consumer
            stream.push_frame(
                rtc.AudioFrame(
                    data=part.astype("<i2").tobytes(),
                    sample_rate=16000,
                    num_channels=1,
                    samples_per_channel=len(part),
                )
            )
        if not started or not ended:
            raise ValueError("clip does not cover VAD overlap boundaries")
        stream.push_frame(_AgentSpeechEndedSentinel())
        stream.end_input()
        await asyncio.wait_for(consumer, timeout=5)
        return verdict
    except RuntimeError:
        # A failed SDK stream can close before the consumer resumes. Prefer its
        # scoring exception to the producer's secondary "stream is closed" error.
        try:
            await asyncio.wait_for(asyncio.shield(consumer), timeout=1)
        except asyncio.TimeoutError:
            pass
        raise
    finally:
        consumer.cancel()
        await asyncio.gather(consumer, return_exceptions=True)
        await stream.aclose()
