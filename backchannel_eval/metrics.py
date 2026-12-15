"""Per-language error rates and detection delays with explicit denominators."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .baselines import Verdict
from .dataset import Clip


@dataclass(frozen=True)
class Metrics:
    """Delays include detected true interruptions only. Undefined values are None."""

    detector: str
    language: str
    backchannels: int
    interruptions: int
    false_interruptions: int
    missed_interruptions: int
    false_interruption_rate: float | None
    missed_interruption_rate: float | None
    median_delay_ms: float | None
    p95_delay_ms: float | None


def summarize(name: str, results: list[tuple[Clip, Verdict]]) -> list[Metrics]:
    """Compute independent per-language rates; never average language percentages."""
    rows: list[Metrics] = []
    for language in sorted({clip.language for clip, _ in results}):
        subset = [(clip, verdict) for clip, verdict in results if clip.language == language]
        backchannels = sum(clip.label == "backchannel" for clip, _ in subset)
        interruptions = len(subset) - backchannels
        false = sum(clip.label == "backchannel" and v.is_interruption for clip, v in subset)
        missed = sum(clip.label == "interruption" and not v.is_interruption for clip, v in subset)
        delays = [
            v.delay * 1000
            for clip, v in subset
            if clip.label == "interruption" and v.is_interruption and v.delay is not None
        ]
        rows.append(
            Metrics(
                name,
                language,
                backchannels,
                interruptions,
                false,
                missed,
                false / backchannels if backchannels else None,
                missed / interruptions if interruptions else None,
                float(np.median(delays)) if delays else None,
                float(np.percentile(delays, 95)) if delays else None,
            )
        )
    return rows


def format_table(rows: list[Metrics]) -> str:
    """Render a plain console table, with n/a for empty metric denominators."""
    lines = [
        "detector       lang  BC   INT  false/BC  missed/INT  FIR     MIR     median ms  p95 ms"
    ]
    for row in rows:
        fir = row.false_interruption_rate
        mir = row.missed_interruption_rate
        median = "n/a" if row.median_delay_ms is None else f"{row.median_delay_ms:.1f}"
        p95 = "n/a" if row.p95_delay_ms is None else f"{row.p95_delay_ms:.1f}"
        fir_text = "n/a" if fir is None else f"{fir:.1%}"
        mir_text = "n/a" if mir is None else f"{mir:.1%}"
        lines.append(
            f"{row.detector:<14} {row.language:<5} {row.backchannels:<4} {row.interruptions:<4} "
            f"{row.false_interruptions:<9} {row.missed_interruptions:<11} "
            f"{fir_text:<7} {mir_text:<7} {median:<10} {p95}"
        )
    return "\n".join(lines)
