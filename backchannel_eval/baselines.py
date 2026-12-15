"""Transparent gate simulations. VAD boundaries and STT text come from annotations.

These are behavioral baselines, not executions of a VAD or STT model. The phrase
matcher independently implements the phrase/filler approach described in LiveKit
PR #6750, extended with explicit Hindi and Telugu phrases.
"""

from __future__ import annotations

import math
import unicodedata
from dataclasses import dataclass

from .dataset import Clip

PHRASES = {
    "en": ("okay", "ok", "yeah", "yes", "thank you", "got it", "uh huh", "mm hmm"),
    "hi": ("हाँ", "हां", "अच्छा", "ठीक है", "haa", "haan", "achha"),
    "te": ("అవును", "సరే", "avunu", "sare"),
}
FILLERS = frozenset(("uh", "um", "hm", "hmm", "mm", "ah", "oh", "हम्म", "హ్మ్"))


def words(text: str) -> list[str]:
    """Split normalized text, preserving Indic combining marks inside words."""
    return "".join(
        c if c.isalnum() or unicodedata.category(c).startswith("M") else " "
        for c in unicodedata.normalize("NFC", text).casefold()
    ).split()


def backchannel_only(text: str, language: str, *, partial: bool = False) -> bool:
    """Consume all phrases/fillers, allowing trailing phrase prefixes on interims."""
    remaining = words(text)
    if not remaining:
        return False
    phrases = sorted((words(p) for p in PHRASES[language]), key=len, reverse=True)
    while remaining:
        matched = next((p for p in phrases if remaining[: len(p)] == p), None)
        if matched:
            remaining = remaining[len(matched) :]
        elif remaining[0] in FILLERS:
            remaining = remaining[1:]
        else:
            return partial and any(p[: len(remaining)] == remaining for p in phrases)
    return True


@dataclass(frozen=True)
class Verdict:
    """A decision and audio-clock delay from speech onset; misses have no delay."""

    is_interruption: bool
    delay: float | None


@dataclass(frozen=True)
class GateBaseline:
    """SDK-style duration/word gates with an optional final transcript phrase filter.

    Annotated speech includes internal pauses. With STT, the SDK's final-transcript
    callback can interrupt regardless of the VAD duration gate (issue #3515).
    These fixtures supply final transcripts only; no early interims are assumed.
    """

    min_interruption_duration: float = 0.5
    min_interruption_words: int = 0
    phrase_filter: bool = False

    def __post_init__(self) -> None:
        if not math.isfinite(self.min_interruption_duration) or self.min_interruption_duration < 0:
            raise ValueError("duration must be finite and nonnegative")
        if self.min_interruption_words < 0:
            raise ValueError("min_interruption_words must be nonnegative")

    def predict(self, clip: Clip) -> Verdict:
        """Apply gates only to transcript text available at transcript_at."""
        if self.min_interruption_words or self.phrase_filter:
            # on_final_transcript calls _interrupt_by_audio_activity directly;
            # that method checks words, but not min_duration. Do not silently
            # "fix" the upstream behavior in the benchmark's STT baseline.
            if len(words(clip.transcript)) < max(1, self.min_interruption_words):
                return Verdict(False, None)
            if self.phrase_filter and backchannel_only(clip.transcript, clip.language):
                return Verdict(False, None)
            return Verdict(True, clip.transcript_at - clip.speech_onset)
        if clip.speech_end - clip.speech_onset + 1e-9 < self.min_interruption_duration:
            return Verdict(False, None)
        return Verdict(True, self.min_interruption_duration)
