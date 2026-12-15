"""Self-hosted interruption detection for LiveKit Agents."""

from .compat import Installation, install
from .detector import LocalInterruptionDetector, LocalInterruptionStream
from .scorer import DurationEnergyScorer, Scorer

__all__ = [
    "DurationEnergyScorer",
    "Installation",
    "LocalInterruptionDetector",
    "LocalInterruptionStream",
    "Scorer",
    "install",
]
