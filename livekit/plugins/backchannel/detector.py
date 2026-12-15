"""Local implementation of LiveKit's adaptive interruption stream protocol."""

from __future__ import annotations

import asyncio
import math
import time
import weakref
from collections import deque
from dataclasses import dataclass
from time import perf_counter_ns

import aiohttp
import numpy as np
import numpy.typing as npt

from livekit import rtc
from livekit.agents.inference.interruption import (
    DEFAULT_INTERRUPTION_CONN_OPTIONS,
    SAMPLE_RATE,
    AdaptiveInterruptionDetector,
    InterruptionCacheEntry,
    InterruptionOptions,
    InterruptionStreamBase,
    OverlappingSpeechEvent,
)
from livekit.agents.types import NOT_GIVEN, APIConnectOptions, NotGivenOr
from livekit.agents.utils import aio, is_given

from .scorer import DurationEnergyScorer, Scorer


class LocalInterruptionDetector(AdaptiveInterruptionDetector):
    """Credential-free CPU detector with the SDK's events, metrics and tuning API.

    Close with ``aclose`` or use an async context manager. Each stream owns one
    worker at a time. Scorers may be shared by several streams and must be thread-safe.
    """

    def __init__(
        self,
        *,
        scorer: Scorer | None = None,
        threshold: float = 0.5,
        min_interruption_duration: float = 0.05,
        max_audio_duration: float = 3.0,
        audio_prefix_duration: float = 1.0,
        detection_interval: float = 0.1,
        inference_timeout: float = 0.7,
    ) -> None:
        # The hosted initializer checks credentials. Initialize its EventEmitter
        # directly, then supply the same options structure for the base stream.
        rtc.EventEmitter.__init__(self)
        self._validate_tuning(threshold, min_interruption_duration)
        if not math.isfinite(max_audio_duration) or not 0.025 <= max_audio_duration <= 3:
            raise ValueError("max_audio_duration must be in [0.025, 3]")
        if (
            not math.isfinite(audio_prefix_duration)
            or not 0 <= audio_prefix_duration < max_audio_duration
        ):
            raise ValueError("audio_prefix_duration must be in [0, max_audio_duration)")
        if (
            not math.isfinite(detection_interval)
            or not 1 / SAMPLE_RATE <= detection_interval <= max_audio_duration
        ):
            raise ValueError("detection_interval must fit within max_audio_duration")
        if not math.isfinite(inference_timeout) or inference_timeout <= 0:
            raise ValueError("inference_timeout must be finite and positive")
        self._opts = InterruptionOptions(
            sample_rate=SAMPLE_RATE,
            threshold=threshold,
            min_frames=math.ceil(min_interruption_duration / 0.025),
            max_audio_duration=max_audio_duration,
            audio_prefix_duration=audio_prefix_duration,
            detection_interval=detection_interval,
            inference_timeout=inference_timeout,
            base_url="",
            api_key="",
            api_secret="",
        )
        self._label = f"{type(self).__module__}.{type(self).__name__}"
        self._sample_rate = SAMPLE_RATE
        self._session: aiohttp.ClientSession | None = None
        self._local_streams: weakref.WeakSet[LocalInterruptionStream] = weakref.WeakSet()
        self._scorer = scorer if scorer is not None else DurationEnergyScorer()
        self._closed = False

    @staticmethod
    def _validate_tuning(threshold: float, duration: float) -> None:
        if not math.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("threshold must be in [0, 1]")
        if not math.isfinite(duration) or not 0 < duration <= 3:
            raise ValueError("min_interruption_duration must be in (0, 3]")

    @property
    def model(self) -> str:
        """Stable model name attached to SDK metrics."""
        return "local backchannel"

    @property
    def provider(self) -> str:
        """Provider name attached to SDK metrics."""
        return "local"

    def _ensure_session(self) -> aiohttp.ClientSession:
        # SDK 1.9.3's base stream unconditionally requests an HTTP session.
        # This session never makes requests and is owned/closed by this detector.
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession()
        return self._session

    # The SDK annotates stream() with its concrete WebSocket class rather than
    # InterruptionStreamBase; this local implementation implements the same protocol.
    def stream(  # type: ignore[override]
        self, *, conn_options: APIConnectOptions = DEFAULT_INTERRUPTION_CONN_OPTIONS
    ) -> LocalInterruptionStream:
        """Start a local stream. Failures are terminal, allowing SDK VAD fallback."""
        if self._closed:
            raise RuntimeError("detector is closed")
        stream = LocalInterruptionStream(model=self, conn_options=conn_options)
        self._local_streams.add(stream)
        return stream

    def update_options(
        self,
        *,
        threshold: NotGivenOr[float] = NOT_GIVEN,
        min_interruption_duration: NotGivenOr[float] = NOT_GIVEN,
    ) -> None:
        """Atomically validate and update tuning shared by existing streams."""
        new_threshold = threshold if is_given(threshold) else self._opts.threshold
        assert is_given(new_threshold)
        duration = (
            min_interruption_duration
            if is_given(min_interruption_duration)
            else self._opts.min_frames * 0.025
        )
        self._validate_tuning(new_threshold, duration)
        self._opts.threshold = new_threshold
        self._opts.min_frames = math.ceil(duration / 0.025)

    async def aclose(self) -> None:
        """Cancel streams, drain metrics and release the SDK's unused HTTP session."""
        self._closed = True
        try:
            await asyncio.gather(*(stream.aclose() for stream in self._local_streams))
        finally:
            if self._session is not None:
                await self._session.close()

    async def __aenter__(self) -> LocalInterruptionDetector:
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.aclose()


@dataclass
class _Window:
    entry: InterruptionCacheEntry
    started_at: float | None


class _WindowChannel(aio.Chan[npt.NDArray[np.int16]]):
    """Register windows before the forwarder can consume another speech boundary."""

    def __init__(self, stream: LocalInterruptionStream) -> None:
        super().__init__()
        self.stream = stream
        self.windows: deque[_Window] = deque()

    def send_nowait(self, value: npt.NDArray[np.int16]) -> None:
        audio = value.copy()
        audio.flags.writeable = False
        entry = InterruptionCacheEntry(speech_input=audio)
        self.stream._cache[entry.created_at] = entry
        self.windows.append(_Window(entry, self.stream._overlap_started_at))
        super().send_nowait(audio)


class LocalInterruptionStream(InterruptionStreamBase):
    """SDK sentinel processing with local scoring and stale-result suppression."""

    def __init__(
        self, *, model: LocalInterruptionDetector, conn_options: APIConnectOptions
    ) -> None:
        self._scorer = model._scorer
        super().__init__(model=model, conn_options=conn_options)

    async def _run(self) -> None:
        windows = _WindowChannel(self)

        async def forward() -> None:
            try:
                await self._forward_data(windows)
            finally:
                windows.close()

        forward_task = asyncio.create_task(forward())
        try:
            async for audio in windows:
                window = windows.windows.popleft()
                entry = window.entry
                if not self._is_current(window):
                    continue
                await self._num_requests.increment()
                started = perf_counter_ns()
                # wait_for is available on Python 3.10. A timeout/cancel discards
                # the worker's eventual result; the worker never mutates stream state.
                probabilities = await asyncio.wait_for(
                    asyncio.to_thread(self._scorer.score, audio, sample_rate=self._sample_rate),
                    timeout=self._opts.inference_timeout,
                )
                elapsed = (perf_counter_ns() - started) / 1e9
                if not self._is_current(window):
                    continue
                if (
                    probabilities.dtype != np.float32
                    or probabilities.ndim != 1
                    or len(probabilities) != len(audio) // 400
                    or not np.all(np.isfinite(probabilities))
                    or np.any((probabilities < 0) | (probabilities > 1))
                ):
                    raise ValueError("scorer must return one float32 probability per 25 ms frame")
                entry.total_duration = (perf_counter_ns() - entry.created_at) / 1e9
                entry.prediction_duration = elapsed
                entry.detection_delay = time.time() - (window.started_at or time.time())
                entry.probabilities = probabilities.copy()
                threshold = self._opts.threshold
                assert is_given(threshold)
                count = self._opts.min_frames
                entry.is_interruption = (
                    len(probabilities) >= count
                    and float(np.partition(probabilities, -count)[-count]) >= threshold
                )
                if entry.is_interruption:
                    if self._user_speech_span is not None:
                        self._update_user_speech_span(self._user_speech_span, entry)
                        self._user_speech_span = None
                    event = OverlappingSpeechEvent.from_cache_entry(
                        entry=entry, is_interruption=True, started_at=window.started_at
                    )
                    event.num_requests = await self._num_requests.get_and_reset()
                    self.send(event)
                    self._overlap_started = False
            await forward_task
        finally:
            await aio.cancel_and_wait(forward_task)

    async def aclose(self) -> None:
        """Cancel scoring and close the unused HTTP session after the last stream."""
        try:
            await super().aclose()
        finally:
            model = self._model
            assert isinstance(model, LocalInterruptionDetector)
            if all(stream._task.done() for stream in model._local_streams):
                if model._session is not None:
                    await model._session.close()

    def _is_current(self, window: _Window) -> bool:
        return (
            self._overlap_started
            and window.started_at == self._overlap_started_at
            and window.entry.created_at in self._cache
        )
