"""Replaceable CPU scoring interface. Scores describe 25 ms frames."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import numpy.typing as npt


class Scorer(Protocol):
    """A synchronous, thread-safe scorer run outside the asyncio event loop.

    Return one probability per complete 25 ms frame, including prefix audio.
    Implementations must finish promptly; cancellation cannot stop a running thread.
    """

    def score(self, audio: npt.NDArray[np.int16], *, sample_rate: int) -> npt.NDArray[np.float32]:
        """Score an immutable mono PCM window without mutating it."""
        ...


@dataclass(frozen=True)
class DurationEnergyScorer:
    """Placeholder: flag energetic speech sustained for at least 600 ms.

    This is not a language or intent classifier. Quiet barge-ins and long
    backchannels are known failure cases. RMS is normalized to full-scale PCM.
    """

    min_speech_duration: float = 0.6
    min_rms: float = 0.02

    def __post_init__(self) -> None:
        if not np.isfinite(self.min_speech_duration) or self.min_speech_duration <= 0:
            raise ValueError("min_speech_duration must be finite and positive")
        if not np.isfinite(self.min_rms) or not 0 < self.min_rms <= 1:
            raise ValueError("min_rms must be in (0, 1]")

    def score(self, audio: npt.NDArray[np.int16], *, sample_rate: int) -> npt.NDArray[np.float32]:
        """Assign 0.9 to a sustained energetic run and 0.1 to other frames."""
        frame_size = int(sample_rate * 0.025)
        frames = audio[: len(audio) // frame_size * frame_size].reshape(-1, frame_size)
        rms = np.sqrt(np.mean((frames.astype(np.float32) / 32768.0) ** 2, axis=1))
        scores = np.full(len(frames), 0.1, dtype=np.float32)
        start = 0
        for end, active in enumerate(rms >= self.min_rms):
            if not active:
                start = end + 1
            elif (end + 1 - start) * 0.025 >= self.min_speech_duration:
                scores[start : end + 1] = 0.9
        return scores
