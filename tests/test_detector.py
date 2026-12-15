"""Drive the real SDK stream with AudioRecognition's sentinel ordering."""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Callable
from typing import TypedDict, cast

import numpy as np
import numpy.typing as npt
import pytest
from opentelemetry.sdk.trace import Span

from livekit import rtc
from livekit.agents.inference import OverlappingSpeechEvent
from livekit.agents.inference.interruption import (
    InterruptionDetectionError,
    _AgentSpeechEndedSentinel,
    _AgentSpeechStartedSentinel,
    _OverlapSpeechEndedSentinel,
    _OverlapSpeechStartedSentinel,
)
from livekit.agents.metrics import InterruptionMetrics
from livekit.plugins.backchannel import (
    DurationEnergyScorer,
    LocalInterruptionDetector,
    LocalInterruptionStream,
)

pytestmark = pytest.mark.unit


def frame(duration: float = 0.1, amplitude: int = 4000) -> rtc.AudioFrame:
    samples = int(16000 * duration)
    return rtc.AudioFrame(
        data=np.full(samples, amplitude, dtype=np.int16).tobytes(),
        sample_rate=16000,
        num_channels=1,
        samples_per_channel=samples,
    )


def start(stream: LocalInterruptionStream, *, new_agent: bool = True) -> None:
    if new_agent:
        stream.push_frame(_AgentSpeechStartedSentinel())
    stream.push_frame(_OverlapSpeechStartedSentinel(speech_duration=0, started_at=time.time()))


async def until(condition: Callable[[], bool]) -> None:
    async def wait() -> None:
        while not condition():
            await asyncio.sleep(0)

    await asyncio.wait_for(wait(), 2)


async def scored(stream: LocalInterruptionStream) -> None:
    await until(lambda: any(e.total_duration is not None for e in stream._cache.values()))


class FixedScorer:
    def __init__(self, probability: float = 0.9) -> None:
        self.probability = probability
        self.calls: list[npt.NDArray[np.int16]] = []

    def score(self, audio: npt.NDArray[np.int16], *, sample_rate: int) -> npt.NDArray[np.float32]:
        assert sample_rate == 16000
        assert not audio.flags.writeable
        self.calls.append(audio.copy())
        return np.full(len(audio) // 400, self.probability, dtype=np.float32)


class BlockingScorer(FixedScorer):
    def __init__(self) -> None:
        super().__init__()
        self.entered = asyncio.Event()
        self.release = threading.Event()
        self.finished = threading.Event()
        self.loop = asyncio.get_running_loop()

    def score(self, audio: npt.NDArray[np.int16], *, sample_rate: int) -> npt.NDArray[np.float32]:
        self.loop.call_soon_threadsafe(self.entered.set)
        try:
            if not self.release.wait(2):
                raise AssertionError("test did not release worker")
            return super().score(audio, sample_rate=sample_rate)
        finally:
            self.finished.set()


async def test_interruption_emits_sdk_event_metrics_and_trace() -> None:
    from opentelemetry.sdk.trace import TracerProvider

    span = cast(Span, TracerProvider().get_tracer(__name__).start_span("user"))
    async with LocalInterruptionDetector(scorer=FixedScorer()) as detector:
        metrics: list[InterruptionMetrics] = []
        detector.on("metrics_collected", metrics.append)
        events: list[OverlappingSpeechEvent] = []
        detector.on("overlapping_speech", events.append)
        stream = detector.stream()
        stream.push_frame(_AgentSpeechStartedSentinel())
        stream.push_frame(_OverlapSpeechStartedSentinel(0, time.time(), span))
        stream.push_frame(frame())
        event = await asyncio.wait_for(anext(stream), 2)
        assert event.is_interruption
        assert not event.agent_ended
        assert event.num_requests == 1
        assert event.probability == pytest.approx(0.9)
        assert event.prediction_duration > 0
        assert event.detection_delay >= 0
        assert event.speech_input is not None and len(event.speech_input) == 1600
        assert events == [event]
        stream.push_frame(_OverlapSpeechEndedSentinel(ended_at=time.time()))
        stream.end_input()
        assert [event async for event in stream] == []
        await stream.aclose()
        assert len(metrics) == 1
        assert metrics[0].num_interruptions == 1
        assert metrics[0].metadata is not None
        assert metrics[0].metadata.model_provider == "local"
        assert span.attributes is not None
        assert "true" in span.attributes.values()
    span.end()


@pytest.mark.parametrize("agent_ended", [False, True])
async def test_overlap_end_preserves_backchannel_and_agent_ended(agent_ended: bool) -> None:
    async with LocalInterruptionDetector(scorer=FixedScorer(0.1)) as detector:
        metrics: list[InterruptionMetrics] = []
        detector.on("metrics_collected", metrics.append)
        stream = detector.stream()
        start(stream)
        stream.push_frame(frame())
        await scored(stream)
        stream.push_frame(
            _OverlapSpeechEndedSentinel(ended_at=time.time(), agent_ended=agent_ended)
        )
        if agent_ended:
            stream.push_frame(_AgentSpeechEndedSentinel())
        stream.end_input()
        events = [event async for event in stream]
        await stream.aclose()
        assert len(events) == 1
        assert not events[0].is_interruption
        assert events[0].agent_ended is agent_ended
        assert events[0].num_requests == 1
        assert events[0].probability == pytest.approx(0.1)
        assert metrics[0].num_backchannels == (0 if agent_ended else 1)


async def test_prefix_shift_batching_and_flush_follow_sdk() -> None:
    scorer = FixedScorer(0.1)
    async with LocalInterruptionDetector(scorer=scorer, audio_prefix_duration=0.2) as detector:
        stream = detector.stream()
        stream.push_frame(frame())  # ignored before agent speech
        stream.push_frame(_AgentSpeechStartedSentinel())
        stream.push_frame(frame(0.5, amplitude=100))
        stream.push_frame(
            _OverlapSpeechStartedSentinel(speech_duration=0.1, started_at=time.time())
        )
        stream.push_frame(frame(0.05, amplitude=200))
        stream.flush()  # does not terminate overlap or force a partial batch
        stream.push_frame(frame(0.05, amplitude=300))
        await scored(stream)
        assert len(scorer.calls) == 1
        assert len(scorer.calls[0]) == 6400  # 200ms prefix + 100ms onset + 100ms batch
        assert np.all(scorer.calls[0][:4800] == 100)
        stream.end_input()
        assert [event async for event in stream] == []


async def test_live_options_apply_to_existing_stream() -> None:
    async with LocalInterruptionDetector(scorer=FixedScorer(0.7), threshold=0.8) as detector:
        stream = detector.stream()
        start(stream)
        stream.push_frame(frame())
        await scored(stream)
        detector.update_options(threshold=0.6, min_interruption_duration=0.2)
        stream.push_frame(frame(0.1))
        event = await asyncio.wait_for(anext(stream), 2)
        assert event.is_interruption
        assert event.num_requests == 2
        assert detector._opts.min_frames == 8


@pytest.mark.parametrize("new_agent", [False, True])
async def test_stale_score_cannot_interrupt_new_overlap_or_agent(new_agent: bool) -> None:
    scorer = BlockingScorer()
    async with LocalInterruptionDetector(scorer=scorer) as detector:
        stream = detector.stream()
        try:
            start(stream)
            stream.push_frame(frame())
            await asyncio.wait_for(scorer.entered.wait(), 2)
            stream.push_frame(
                _OverlapSpeechEndedSentinel(ended_at=time.time(), agent_ended=new_agent)
            )
            if new_agent:
                stream.push_frame(_AgentSpeechEndedSentinel())
            start(stream, new_agent=new_agent)
            event = await asyncio.wait_for(anext(stream), 2)
            assert event.agent_ended is new_agent
            scorer.release.set()
            stream.push_frame(frame())
            event = await asyncio.wait_for(anext(stream), 2)
            assert event.is_interruption
            assert event.num_requests == 1
            stream.end_input()
            assert [event async for event in stream] == []
        finally:
            scorer.release.set()
            await until(scorer.finished.is_set)


async def test_close_during_scoring_discards_result_without_waiting_for_worker() -> None:
    scorer = BlockingScorer()
    async with LocalInterruptionDetector(scorer=scorer) as detector:
        stream = detector.stream()
        try:
            start(stream)
            stream.push_frame(frame())
            await asyncio.wait_for(scorer.entered.wait(), 2)
            await asyncio.wait_for(stream.aclose(), 1)
            assert not scorer.finished.is_set()
            assert stream._task.done() and stream._metrics_task.done()
            with pytest.raises(RuntimeError):
                stream.push_frame(frame())
        finally:
            scorer.release.set()
            await until(scorer.finished.is_set)


@pytest.mark.parametrize("invalid_output", [False, True])
async def test_scoring_error_is_terminal_and_emitted_for_vad_fallback(invalid_output: bool) -> None:
    class FailingScorer:
        def score(
            self, audio: npt.NDArray[np.int16], *, sample_rate: int
        ) -> npt.NDArray[np.float32]:
            if invalid_output:
                return np.array([float("nan")], dtype=np.float32)
            raise ValueError("broken scorer")

    async with LocalInterruptionDetector(scorer=FailingScorer()) as detector:
        errors: list[InterruptionDetectionError] = []
        detector.on("error", errors.append)
        stream = detector.stream()
        start(stream)
        stream.push_frame(frame())
        with pytest.raises(ValueError):
            await asyncio.wait_for(anext(stream), 2)
        assert len(errors) == 1
        assert not errors[0].recoverable
        assert errors[0].label == detector.label


async def test_timeout_is_terminal() -> None:
    scorer = BlockingScorer()
    async with LocalInterruptionDetector(scorer=scorer, inference_timeout=0.01) as detector:
        errors: list[InterruptionDetectionError] = []
        detector.on("error", errors.append)
        stream = detector.stream()
        try:
            start(stream)
            stream.push_frame(frame())
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(anext(stream), 2)
            assert len(errors) == 1 and not errors[0].recoverable
        finally:
            scorer.release.set()
            await until(scorer.finished.is_set)


@pytest.mark.parametrize(
    "duration,amplitude,expected", [(0.2, 4000, False), (0.8, 4000, True), (0.8, 0, False)]
)
async def test_default_heuristic(duration: float, amplitude: int, expected: bool) -> None:
    async with LocalInterruptionDetector() as detector:
        stream = detector.stream()
        start(stream)
        stream.push_frame(frame(duration, amplitude))
        await scored(stream)
        if not expected:
            stream.push_frame(_OverlapSpeechEndedSentinel(ended_at=time.time()))
        event = await asyncio.wait_for(anext(stream), 2)
        assert event.is_interruption is expected


def test_duration_energy_requires_contiguous_speech() -> None:
    audio = np.concatenate(
        [
            np.full(4800, 4000, dtype=np.int16),
            np.zeros(400, dtype=np.int16),
            np.full(4800, 4000, dtype=np.int16),
        ]
    )
    assert np.max(DurationEnergyScorer().score(audio, sample_rate=16000)) < 0.5


class DetectorOptions(TypedDict, total=False):
    threshold: float
    min_interruption_duration: float
    max_audio_duration: float
    audio_prefix_duration: float
    detection_interval: float
    inference_timeout: float


@pytest.mark.parametrize(
    "kwargs",
    [
        {"threshold": float("nan")},
        {"threshold": 1.1},
        {"min_interruption_duration": 0},
        {"max_audio_duration": 4},
        {"audio_prefix_duration": 3},
        {"detection_interval": 0},
        {"inference_timeout": 0},
    ],
)
def test_invalid_options_rejected(kwargs: DetectorOptions) -> None:
    with pytest.raises(ValueError):
        LocalInterruptionDetector(**kwargs)


async def test_invalid_update_is_atomic_and_closed_detector_rejects_streams() -> None:
    detector = LocalInterruptionDetector()
    with pytest.raises(ValueError):
        detector.update_options(threshold=0.9, min_interruption_duration=-1)
    assert detector._opts.threshold == 0.5
    await detector.aclose()
    with pytest.raises(RuntimeError, match="closed"):
        detector.stream()


async def test_end_input_drains_queued_scoring() -> None:
    async with LocalInterruptionDetector(scorer=FixedScorer()) as detector:
        stream = detector.stream()
        start(stream)
        stream.push_frame(frame())
        stream.end_input()
        events = [event async for event in stream]
        assert len(events) == 1 and events[0].is_interruption
        with pytest.raises(RuntimeError):
            stream.flush()


async def test_forwarder_error_is_propagated_without_hanging(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from livekit.agents.utils import aio

    async with LocalInterruptionDetector() as detector:
        stream = detector.stream()

        async def broken_forwarder(output_ch: aio.Chan[npt.NDArray[np.int16]]) -> None:
            raise ValueError("invalid input")

        monkeypatch.setattr(stream, "_forward_data", broken_forwarder)
        with pytest.raises(ValueError, match="invalid input"):
            await asyncio.wait_for(anext(stream), 2)


async def test_closing_one_stream_preserves_sibling_and_reopening_is_safe() -> None:
    async with LocalInterruptionDetector(scorer=FixedScorer()) as detector:
        first, second = detector.stream(), detector.stream()
        await first.aclose()
        assert detector._session is not None and not detector._session.closed
        start(second)
        second.push_frame(frame())
        assert (await asyncio.wait_for(anext(second), 2)).is_interruption
        await second.aclose()
        assert detector._session.closed
        third = detector.stream()
        assert not detector._session.closed
        start(third)
        third.push_frame(frame())
        assert (await asyncio.wait_for(anext(third), 2)).is_interruption
