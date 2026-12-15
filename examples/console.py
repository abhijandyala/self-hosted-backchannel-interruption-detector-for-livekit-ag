"""Credential-free console replay of the SDK interruption protocol.

Run: uv run python examples/console.py
No server, microphone, model download or provider API is used.
"""

from __future__ import annotations

import asyncio
import time

import numpy as np

from livekit import rtc
from livekit.agents.inference.interruption import (
    _AgentSpeechEndedSentinel,
    _AgentSpeechStartedSentinel,
    _OverlapSpeechEndedSentinel,
    _OverlapSpeechStartedSentinel,
)
from livekit.plugins.backchannel import LocalInterruptionDetector


async def replay(name: str, *, duration: float, agent_ended: bool = False) -> None:
    """Replay synthetic energetic speech, paced like a live 100 ms input stream."""
    async with LocalInterruptionDetector() as detector:
        stream = detector.stream()
        stream.push_frame(_AgentSpeechStartedSentinel())
        stream.push_frame(_OverlapSpeechStartedSentinel(speech_duration=0, started_at=time.time()))
        for _ in range(round(duration / 0.1)):
            stream.push_frame(
                rtc.AudioFrame(
                    data=np.full(1600, 4000, dtype=np.int16).tobytes(),
                    sample_rate=16000,
                    num_channels=1,
                    samples_per_channel=1600,
                )
            )
            await asyncio.sleep(0.1)
        stream.push_frame(
            _OverlapSpeechEndedSentinel(ended_at=time.time(), agent_ended=agent_ended)
        )
        stream.push_frame(_AgentSpeechEndedSentinel())
        stream.end_input()
        async for event in stream:
            verdict = "interruption" if event.is_interruption else "backchannel"
            if event.agent_ended:
                verdict = "agent_ended"
            print(f"{name}: {verdict}")


async def main() -> None:
    """Show interruption, backchannel and inconclusive agent-ended events."""
    await replay("short acknowledgment", duration=0.2)
    await replay("sustained speech", duration=0.8)
    await replay("agent finishes during overlap", duration=0.1, agent_ended=True)


if __name__ == "__main__":
    asyncio.run(main())
