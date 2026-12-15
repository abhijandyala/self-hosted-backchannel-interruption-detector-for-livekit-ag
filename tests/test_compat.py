"""Exercise the shim against real SDK session/activity configuration checks."""

from __future__ import annotations

from typing import Literal
from unittest.mock import Mock

import pytest

from livekit.agents import Agent, AgentSession, TurnHandlingOptions, inference, stt, vad
from livekit.agents.types import NOT_GIVEN
from livekit.agents.voice.agent_activity import AgentActivity
from livekit.plugins import backchannel
from livekit.plugins.backchannel import compat

pytestmark = pytest.mark.unit


async def test_install_replaces_only_constructor_and_restores_resolver() -> None:
    original = AgentActivity._resolve_interruption_detection
    hosted_class = inference.AdaptiveInterruptionDetector
    async with backchannel.LocalInterruptionDetector() as detector:
        with backchannel.install(detector):
            session: AgentSession[None] = AgentSession(
                stt=Mock(spec=stt.STT),
                vad=Mock(spec=vad.VAD),
                turn_handling=TurnHandlingOptions(interruption={"mode": "adaptive"}),
            )
            try:
                activity = AgentActivity(Agent(instructions="test"), session)
                assert activity._interruption_detector is detector
                assert inference.AdaptiveInterruptionDetector is hosted_class
                assert isinstance(detector, hosted_class)
                with pytest.raises(RuntimeError, match="already installed"):
                    backchannel.install()
            finally:
                await session.aclose()
    assert AgentActivity._resolve_interruption_detection is original


@pytest.mark.parametrize(
    "case", ["vad", "agent_vad", "no_vad", "no_stt", "manual", "disabled", "text_only"]
)
async def test_original_incompatibility_and_vad_checks_are_preserved(
    case: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    mode: Literal["adaptive", "vad"] = "vad" if case == "vad" else "adaptive"
    session: AgentSession[None] = AgentSession(
        stt=NOT_GIVEN if case == "no_stt" else Mock(spec=stt.STT),
        vad=None if case == "no_vad" else Mock(spec=vad.VAD),
        turn_handling=TurnHandlingOptions(
            turn_detection="manual" if case == "manual" else "vad",
            interruption={
                "mode": mode,
                "enabled": case != "disabled",
            },
        ),
    )
    if case == "text_only":
        monkeypatch.setattr(AgentSession, "_text_only", property(lambda _: True))
    agent = Agent(
        instructions="test",
        turn_handling=TurnHandlingOptions(interruption={"mode": "vad"})
        if case == "agent_vad"
        else TurnHandlingOptions(),
    )
    try:
        with backchannel.install():
            activity = AgentActivity(agent, session)
            assert activity._interruption_detector is None
    finally:
        await session.aclose()


async def test_default_factory_is_credential_free() -> None:
    with backchannel.install():
        session: AgentSession[None] = AgentSession(
            stt=Mock(spec=stt.STT),
            vad=Mock(spec=vad.VAD),
            turn_handling=TurnHandlingOptions(interruption={"mode": "adaptive"}),
        )
        try:
            activity = AgentActivity(Agent(instructions="test"), session)
            detector = activity._interruption_detector
            assert isinstance(detector, backchannel.LocalInterruptionDetector)
            await detector.aclose()
        finally:
            await session.aclose()


def test_untested_sdk_version_warns(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(compat, "version", lambda _: "1.10.0")
    with backchannel.install():
        assert "untested" in caplog.text


def test_changed_resolver_fails_without_patching(monkeypatch: pytest.MonkeyPatch) -> None:
    replacement = Mock()
    monkeypatch.setattr(AgentActivity, "_resolve_interruption_detection", replacement)
    with pytest.raises(RuntimeError, match="resolver changed"):
        backchannel.install()
    assert AgentActivity._resolve_interruption_detection is replacement


def test_uninstall_does_not_overwrite_another_patch(monkeypatch: pytest.MonkeyPatch) -> None:
    handle = backchannel.install()
    replacement = Mock()
    monkeypatch.setattr(AgentActivity, "_resolve_interruption_detection", replacement)
    handle.uninstall()
    assert AgentActivity._resolve_interruption_detection is replacement
    # Restore the real resolver rather than pytest's snapshot of our installed one.
    monkeypatch.undo()
    setattr(AgentActivity, compat._RESOLVER_NAME, handle._original)


async def test_terminal_local_error_triggers_sdk_vad_fallback() -> None:
    from livekit.agents.inference.interruption import InterruptionDetectionError
    from livekit.agents.voice.audio_recognition import AudioRecognition

    async with backchannel.LocalInterruptionDetector() as detector:
        with backchannel.install(detector):
            session: AgentSession[None] = AgentSession(
                stt=Mock(spec=stt.STT),
                vad=Mock(spec=vad.VAD),
                turn_handling=TurnHandlingOptions(interruption={"mode": "adaptive"}),
            )
            try:
                activity = AgentActivity(Agent(instructions="test"), session)
                recognition = Mock(spec=AudioRecognition)
                activity._audio_recognition = recognition
                detector.on("error", activity._on_error)
                detector.emit(
                    "error",
                    InterruptionDetectionError(
                        label=detector.label,
                        error=ValueError("scorer failed"),
                        recoverable=False,
                    ),
                )
                assert not activity._interruption_detection_enabled
                assert activity.interruption_by_audio_activity_enabled
                recognition._update_interruption_detection.assert_called_once_with(None)
            finally:
                await session.aclose()
