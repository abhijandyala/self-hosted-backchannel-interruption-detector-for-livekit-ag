"""Hermetic tests of bundled CPU inference, feature extraction and data separation."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from backchannel_eval.audio import read_wav, resample
from backchannel_eval.dataset import DATA, Source, build, digest, load_manifest
from livekit.plugins.backchannel import LocalInterruptionDetector, OnnxScorer
from livekit.plugins.backchannel.features import MODELS, log_mel

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def scorer() -> OnnxScorer:
    return OnnxScorer()


def test_features_shape_finite_and_silence() -> None:
    for size in (1, 399, 400, 1600, 48000):
        features = log_mel(np.zeros(size, dtype=np.int16))
        assert features.dtype == np.float32
        assert features.shape == (1, 80, max(400, size) // 160)
        assert np.all(np.isfinite(features))
        assert np.all(features == -1.5)


@pytest.mark.parametrize("level", [-1, 1])
def test_quiet_features_respect_silence_floor(level: int) -> None:
    features = log_mel(np.full(1600, level, dtype=np.int16))
    assert np.all(features >= -1.5)
    assert np.any(features == -1.5)
    assert np.any(features > -1.5)


def test_cpu_inference_contract_and_concurrent_read_only_calls(scorer: OnnxScorer) -> None:
    assert scorer._session.get_providers() == ["CPUExecutionProvider"]
    audio, rate = read_wav(DATA / "sources/tts-en-interruption-2.wav")
    audio = resample(audio, rate, 16000)[:48000]
    original = audio.copy()
    audio.flags.writeable = False
    expected = scorer.score(audio, sample_rate=16000)
    assert expected.shape == (len(audio) // 400,)
    assert expected.dtype == np.float32
    assert np.all(np.isfinite(expected)) and np.all((0 <= expected) & (expected <= 1))
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(lambda _: scorer.score(audio, sample_rate=16000), range(6)))
    assert all(np.array_equal(result, expected) for result in results)
    assert np.array_equal(audio, original)
    assert not scorer.score(np.zeros(4000, dtype=np.int16), sample_rate=16000).any()
    assert scorer.score(np.zeros(399, dtype=np.int16), sample_rate=16000).size == 0


@pytest.mark.parametrize(
    "rate,size,dtype", [(8000, 400, np.int16), (16000, 48001, np.int16), (16000, 400, np.float32)]
)
def test_classifier_rejects_unsupported_input(
    scorer: OnnxScorer, rate: int, size: int, dtype: type[np.generic]
) -> None:
    with pytest.raises(ValueError):
        scorer.score(np.zeros(size, dtype=dtype), sample_rate=rate)


def test_classifier_detects_corrupt_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "provenance.json").write_bytes((MODELS / "provenance.json").read_bytes())
    (tmp_path / "classifier.onnx").write_bytes(b"bad weights")
    monkeypatch.setattr("livekit.plugins.backchannel.features.MODELS", tmp_path)
    with pytest.raises(ValueError, match="checksum"):
        OnnxScorer()


def test_train_dev_test_are_separate_and_model_records_training_inputs(tmp_path: Path) -> None:
    sources = [
        Source.model_validate(row)
        for filename in ("tts.json", "voices.json", "natural.json")
        for row in json.loads((DATA / "sources" / filename).read_text())
    ]
    by_split = {
        split: {s.sha256 for s in sources if s.split == split and s.label != "agent"}
        for split in ("train", "dev", "test")
    }
    assert not by_split["train"] & (by_split["dev"] | by_split["test"])
    assert not by_split["dev"] & by_split["test"]
    for source in sources:
        assert digest(DATA / "sources" / source.path) == source.sha256
    card = json.loads((MODELS / "provenance.json").read_text())
    test_sources = {s.id for s in sources if s.split == "test"}
    assert not test_sources & set(card["train_sources"] + card["dev_sources"])
    assert digest(MODELS / "classifier.onnx") == card["model_sha256"]
    assert (MODELS / "classifier.onnx").stat().st_size < 50_000_000
    manifest = build(tmp_path, split="test")
    clips = load_manifest(manifest)
    assert len(clips) == 45
    assert {c.split for c in clips} == {"test"}
    for language in ("en", "hi", "te"):
        assert sum(c.language == language and c.kind == "natural-read" for c in clips) == 8
        assert sum(c.language == language and c.label == "backchannel" for c in clips) == 4


async def test_classifier_runs_in_executor_without_network(scorer: OnnxScorer) -> None:
    import asyncio
    import threading
    import time

    from livekit import rtc
    from livekit.agents.inference.interruption import (
        _AgentSpeechStartedSentinel,
        _OverlapSpeechEndedSentinel,
        _OverlapSpeechStartedSentinel,
    )

    main_thread = threading.get_ident()
    worker_threads: list[int] = []

    class ObservedScorer:
        def score(
            self, audio: np.typing.NDArray[np.int16], *, sample_rate: int
        ) -> np.typing.NDArray[np.float32]:
            worker_threads.append(threading.get_ident())
            return scorer.score(audio, sample_rate=sample_rate)

    async with LocalInterruptionDetector(scorer=ObservedScorer()) as detector:
        stream = detector.stream()
        stream.push_frame(_AgentSpeechStartedSentinel())
        stream.push_frame(_OverlapSpeechStartedSentinel(speech_duration=0, started_at=time.time()))
        stream.push_frame(
            rtc.AudioFrame(
                data=bytes(3200), sample_rate=16000, num_channels=1, samples_per_channel=1600
            )
        )
        for _ in range(100):
            if (
                worker_threads
                and stream._cache
                and any(e.probabilities is not None for e in stream._cache.values())
            ):
                break
            await asyncio.sleep(0.01)
        stream.push_frame(_OverlapSpeechEndedSentinel(ended_at=time.time()))
        stream.end_input()
        events = [event async for event in stream]
        assert worker_threads and all(t != main_thread for t in worker_threads)
        assert len(events) == 1 and not events[0].is_interruption


@pytest.mark.parametrize("language", ["en", "hi", "te"])
async def test_held_out_labeled_stream_regression(
    language: str, scorer: OnnxScorer, tmp_path: Path
) -> None:
    """Catch constant/saturated outputs using actual held-out speech and SDK windows."""
    from backchannel_eval.replay import replay

    manifest = build(tmp_path, split="test")
    selected = [
        c
        for c in load_manifest(manifest)
        if c.language == language and c.clip.endswith(("backchannel-3.wav", "interruption-0.wav"))
    ]
    assert {c.label for c in selected} == {"backchannel", "interruption"}
    async with LocalInterruptionDetector(scorer=scorer) as detector:
        for clip in selected:
            verdict = await replay(detector, clip, manifest.parent)
            assert verdict.is_interruption == (clip.label == "interruption"), clip.clip
