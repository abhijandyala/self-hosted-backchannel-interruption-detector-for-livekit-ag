"""Explicit, reversible adapter for the SDK's string-only detector configuration."""

from __future__ import annotations

import logging
from collections.abc import Callable
from importlib.metadata import version
from types import FunctionType, ModuleType
from typing import cast

from livekit.agents import inference
from livekit.agents.voice.agent_activity import AgentActivity

from .detector import LocalInterruptionDetector

logger = logging.getLogger(__name__)
_Resolver = Callable[[AgentActivity], inference.AdaptiveInterruptionDetector | None]
_active: Installation | None = None
_RESOLVER_NAME = "_resolve_interruption_detection"
_DETECTOR_NAME = "AdaptiveInterruptionDetector"


class Installation:
    """Handle for restoring the SDK resolver. Also usable as a context manager."""

    def __init__(self, original: _Resolver, replacement: _Resolver) -> None:
        self._original = original
        self._replacement = replacement

    def uninstall(self) -> None:
        """Restore only our own patch; never overwrite another library's patch."""
        global _active
        if AgentActivity._resolve_interruption_detection is self._replacement:
            setattr(AgentActivity, _RESOLVER_NAME, self._original)
        if _active is self:
            _active = None

    def __enter__(self) -> Installation:
        return self

    def __exit__(self, *args: object) -> None:
        self.uninstall()


def install(detector: LocalInterruptionDetector | None = None) -> Installation:
    """Swap only the constructor used by the SDK's existing resolver.

    Call before starting sessions and set interruption mode to ``adaptive``.
    This is a process-wide, opt-in patch tested only with livekit-agents 1.9.3.
    Explicit VAD mode and every original compatibility check still apply.
    If supplied, the detector is caller-owned and must be closed by the caller.
    """
    global _active
    if _active is not None:
        raise RuntimeError("backchannel is already installed")
    installed_version = version("livekit-agents")
    if installed_version != "1.9.3":
        logger.warning(
            "backchannel compatibility shim is untested with livekit-agents %s; tested: 1.9.3",
            installed_version,
        )
    original = AgentActivity._resolve_interruption_detection
    if not isinstance(original, FunctionType) or not {
        "inference",
        "AdaptiveInterruptionDetector",
    }.issubset(original.__code__.co_names):
        raise RuntimeError(
            "SDK interruption resolver changed; compatibility shim cannot be installed"
        )

    def factory() -> LocalInterruptionDetector:
        return detector if detector is not None else LocalInterruptionDetector()

    # Give this function its own inference namespace. Temporarily changing the
    # real inference module would also affect unrelated sessions and isinstance
    # checks. Cloning preserves upstream's guard logic without copying its body.
    proxy = ModuleType(inference.__name__)
    proxy.__dict__.update(vars(inference))
    setattr(proxy, _DETECTOR_NAME, factory)
    resolver_globals = dict(original.__globals__, inference=proxy)
    replacement = FunctionType(
        original.__code__,
        resolver_globals,
        original.__name__,
        original.__defaults__,
        original.__closure__,
    )
    replacement.__kwdefaults__ = original.__kwdefaults__
    typed_replacement = cast(_Resolver, replacement)
    handle = Installation(original, typed_replacement)
    setattr(AgentActivity, _RESOLVER_NAME, typed_replacement)
    _active = handle
    return handle
