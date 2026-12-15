"""Hermetic coverage of source provenance, telephony processing, gates and SDK replay."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import types
from dataclasses import asdict
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest
from pydantic import ValidationError

from backchannel_eval.__main__ import evaluate
from backchannel_eval.audio import mulaw_roundtrip, read_wav, resample, telephony
from backchannel_eval.baselines import GateBaseline, Verdict, backchannel_only, words
from backchannel_eval.dataset import DATA, Clip, Source, build, digest, load_manifest, safe_path
from backchannel_eval.metrics import format_table, summarize
from backchannel_eval.replay import replay
from livekit.agents.inference.interruption import (
    _AgentSpeechEndedSentinel,
    _AgentSpeechStartedSentinel,
    _OverlapSpeechEndedSentinel,
    _OverlapSpeechStartedSentinel,
)
from livekit.plugins.backchannel import LocalInterruptionDetector

pytestmark = pytest.mark.unit


def annotated(**updates: object) -> Clip:
    """A standalone annotation for analytical gate/metric tests."""
    values: dict[str, object] = {
        "clip": "sample.wav",
        "language": "en",
        "label": "interruption",
        "speech_onset": 0.4,
        "speech_end": 1.4,
        "transcript": "wait please",
        "transcript_at": 1.5,
        "sha256": "a" * 64,
        "sources": ["test"],
        "license": "CC0-1.0",
        "seed": 6033,
        "packet_loss": 0.02,
    }
    return Clip.model_validate(values | updates)


def test_checked_fixture_provenance_and_balance() -> None:
    clips = load_manifest(DATA / "manifest.jsonl")
    assert len(clips) == 24
    sources = {
        source.id: source
        for filename in ("tts.json", "fleurs.json")
        for record in json.loads((DATA / "sources" / filename).read_text())
        for source in [Source.model_validate(record)]
    }
    for source in sources.values():
        assert digest(DATA / "sources" / source.path) == source.sha256
    for language in ("en", "hi", "te"):
        assert sum(c.language == language and c.label == "backchannel" for c in clips) == 4
        assert sum(c.language == language and c.label == "interruption" for c in clips) == 4
    for clip in clips:
        assert set(clip.sources) <= sources.keys()
        assert clip.license == sources[clip.sources[0]].license
        audio, rate = read_wav(DATA / clip.clip)
        assert rate == 8000 and len(audio) > 0
        assert clip.transcript_at == pytest.approx(clip.speech_end + 0.1)
        # Prefix contains quiet agent leakage, rather than a silent artificial start.
        assert 0 < np.max(np.abs(audio[: int(clip.speech_onset * rate)])) < 2000


def test_offline_builder_reproduces_committed_bytes(tmp_path: Path) -> None:
    manifest = build(tmp_path)
    expected = (DATA / "manifest.jsonl").read_bytes()
    assert manifest.read_bytes() == expected
    for clip in load_manifest(manifest):
        assert (tmp_path / clip.clip).read_bytes() == (DATA / clip.clip).read_bytes()


def test_mulaw_golden_values_and_packet_loss() -> None:
    pcm = np.array([0, 1000, -1000, 32767, -32768], dtype=np.int16)
    assert mulaw_roundtrip(pcm).tolist() == [0, 988, -988, 32124, -32124]
    tone = (8000 * np.sin(2 * np.pi * 400 * np.arange(16000) / 16000)).astype(np.int16)
    first = telephony(tone, seed=6033, packet_loss=0.1)
    assert np.array_equal(first, telephony(tone, seed=6033, packet_loss=0.1))
    assert not np.array_equal(first, telephony(tone, seed=6034, packet_loss=0.1))
    assert len(first) == 8000
    assert np.all(telephony(tone, seed=0, packet_loss=1) == 0)
    with pytest.raises(ValueError):
        telephony(tone, seed=0, packet_loss=-0.1)


def test_resampler_filters_above_nyquist() -> None:
    time = np.arange(16000) / 16000
    low = resample((10000 * np.sin(2 * np.pi * 1000 * time)).astype(np.int16), 16000, 8000)
    high = resample((10000 * np.sin(2 * np.pi * 6000 * time)).astype(np.int16), 16000, 8000)
    assert np.sqrt(np.mean(high[100:-100].astype(np.float64) ** 2)) < 0.01 * np.sqrt(
        np.mean(low[100:-100].astype(np.float64) ** 2)
    )


@pytest.mark.parametrize(
    "updates",
    [
        {"label": "unknown"},
        {"speech_onset": float("nan")},
        {"speech_end": 0.1},
        {"transcript_at": 1.0},
        {"sha256": "bad"},
    ],
)
def test_invalid_annotations_rejected(updates: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        annotated(**updates)


def test_manifest_rejects_missing_corrupt_duplicate_and_escaping_audio(tmp_path: Path) -> None:
    sample = load_manifest(DATA / "manifest.jsonl")[0]
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(sample.model_dump_json() + "\n" + sample.model_dump_json())
    with pytest.raises(ValueError, match="unique"):
        load_manifest(manifest)
    manifest.write_text(sample.model_dump_json())
    with pytest.raises(FileNotFoundError):
        load_manifest(manifest)
    (tmp_path / "clips").mkdir()
    (tmp_path / sample.clip).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        load_manifest(manifest)
    with pytest.raises(ValueError, match="escapes"):
        safe_path(tmp_path, "../elsewhere.wav")


@pytest.mark.parametrize(
    "text,language,expected",
    [
        ("Okay, uh thank you!", "en", True),
        ("okay but wait", "en", False),
        ("uh huh", "en", True),
        ("huh", "en", False),
        ("", "en", False),
        ("हाँ अच्छा", "hi", True),
        ("अच्छा रुको", "hi", False),
        ("అవును సరే", "te", True),
        ("అవును ఆగండి", "te", False),
    ],
)
def test_phrase_filter(text: str, language: str, expected: bool) -> None:
    assert backchannel_only(text, language) is expected
    assert words("అవును") == ["అవును"]


def test_partial_phrase_and_duration_word_gates() -> None:
    assert backchannel_only("thank", "en", partial=True)
    assert not backchannel_only("thank", "en")
    assert not backchannel_only("thank god", "en", partial=True)
    clip = annotated()
    assert GateBaseline().predict(clip) == Verdict(True, 0.5)
    assert GateBaseline(min_interruption_words=2).predict(clip) == Verdict(True, 1.1)
    assert not GateBaseline(min_interruption_words=3).predict(clip).is_interruption
    assert not GateBaseline(1.1).predict(clip).is_interruption
    assert not GateBaseline(0.5, 1, True).predict(annotated(transcript="okay")).is_interruption
    # The final STT callback bypasses min_duration, as reported in #3515.
    short = annotated(speech_end=0.6, transcript_at=0.7)
    assert not GateBaseline(0.5).predict(short).is_interruption
    short_verdict = GateBaseline(0.5, 2).predict(short)
    assert short_verdict.is_interruption and short_verdict.delay == pytest.approx(0.3)
    assert GateBaseline(0.5, 1, True).predict(short).is_interruption


def test_metric_denominators_and_delay_exclude_false_and_missed_events() -> None:
    results = [
        (annotated(label="backchannel"), Verdict(True, 0.01)),
        (annotated(label="backchannel"), Verdict(False, None)),
        (annotated(), Verdict(True, 0.3)),
        (annotated(), Verdict(False, None)),
        (annotated(language="hi"), Verdict(False, None)),
    ]
    english, hindi = summarize("test", results)
    assert english.false_interruption_rate == english.missed_interruption_rate == 0.5
    assert english.median_delay_ms == english.p95_delay_ms == 300
    assert hindi.false_interruption_rate is None
    assert hindi.missed_interruption_rate == 1
    assert hindi.median_delay_ms is None
    assert "n/a" in format_table([english, hindi])
    assert all(np.isfinite(v) for v in asdict(english).values() if isinstance(v, float))


class ConstantScorer:
    """A deterministic positive stream scorer to check detection timing."""

    def score(self, audio: npt.NDArray[np.int16], *, sample_rate: int) -> npt.NDArray[np.float32]:
        return np.full(len(audio) // 400, 0.9, dtype=np.float32)


@pytest.mark.parametrize("language", ["en", "hi", "te"])
async def test_fixture_subset_replays_actual_stream(language: str) -> None:
    clip = next(
        c
        for c in load_manifest(DATA / "manifest.jsonl")
        if c.language == language and c.label == "interruption" and "tts" in c.clip
    )
    async with LocalInterruptionDetector(scorer=ConstantScorer()) as detector:
        result = await replay(detector, clip, DATA)
        assert result.is_interruption
        assert result.delay is not None and 0.1 <= result.delay < 0.5


async def test_replay_sentinel_order_and_vad_lookback(monkeypatch: pytest.MonkeyPatch) -> None:
    clip = load_manifest(DATA / "manifest.jsonl")[0]
    async with LocalInterruptionDetector() as detector:
        stream = detector.stream()
        original = stream.push_frame
        frames: list[object] = []

        def record(frame: object) -> None:
            frames.append(frame)
            original(frame)  # type: ignore[arg-type]

        monkeypatch.setattr(stream, "push_frame", record)
        monkeypatch.setattr(detector, "stream", lambda: stream)
        await replay(detector, clip, DATA)
        boundaries = [f for f in frames if not hasattr(f, "samples_per_channel")]
        assert [type(f) for f in boundaries] == [
            _AgentSpeechStartedSentinel,
            _OverlapSpeechStartedSentinel,
            _OverlapSpeechEndedSentinel,
            _AgentSpeechEndedSentinel,
        ]
        assert isinstance(boundaries[1], _OverlapSpeechStartedSentinel)
        assert boundaries[1]._speech_duration == pytest.approx(0.1)
        assert stream._task.done() and stream._metrics_task.done()


async def test_cli_evaluation_emits_all_baselines_and_machine_report(tmp_path: Path) -> None:
    # The default command uses all 24; this small six-clip subset keeps CI hermetic and fast.
    clips = load_manifest(DATA / "manifest.jsonl")
    subset = [c for c in clips if c.clip.endswith(("backchannel-0.wav", "interruption-0.wav"))]
    for clip in subset:
        path = tmp_path / clip.clip
        path.parent.mkdir(exist_ok=True)
        path.write_bytes((DATA / clip.clip).read_bytes())
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("\n".join(c.model_dump_json() for c in subset))
    report = tmp_path / "result.json"
    rows = await evaluate(
        argparse.Namespace(
            manifest=manifest,
            detector="heuristic",
            min_interruption_duration=0.5,
            min_interruption_words=2,
            json_output=report,
        )
    )
    assert len(rows) == 12
    assert {row.detector for row in rows} == {"vad", "vad-words", "phrase-list", "heuristic"}
    payload = json.loads(report.read_text())
    assert payload["manifest_sha256"] == digest(manifest)
    assert len(payload["predictions"]) == 6
    assert len(payload["metrics"]) == 12


async def test_replay_scoring_failure_propagates_and_closes_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class BrokenScorer:
        def score(
            self, audio: npt.NDArray[np.int16], *, sample_rate: int
        ) -> npt.NDArray[np.float32]:
            raise ValueError("evaluation scorer failed")

    clip = load_manifest(DATA / "manifest.jsonl")[0]
    async with LocalInterruptionDetector(scorer=BrokenScorer()) as detector:
        stream = detector.stream()
        monkeypatch.setattr(detector, "stream", lambda: stream)
        with pytest.raises(ValueError, match="evaluation scorer failed"):
            await replay(detector, clip, DATA)
        assert stream._task.done() and stream._metrics_task.done()
        assert detector._session is not None and detector._session.closed


async def test_replay_cancellation_closes_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    clip = load_manifest(DATA / "manifest.jsonl")[0]
    async with LocalInterruptionDetector() as detector:
        stream = detector.stream()
        monkeypatch.setattr(detector, "stream", lambda: stream)
        task = asyncio.create_task(replay(detector, clip, DATA))
        await asyncio.sleep(0.03)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert stream._task.done() and stream._metrics_task.done()
        assert detector._session is not None and detector._session.closed


async def test_custom_factory_is_owned_and_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clip = load_manifest(DATA / "manifest.jsonl")[0]
    path = tmp_path / clip.clip
    path.parent.mkdir()
    path.write_bytes((DATA / clip.clip).read_bytes())
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(clip.model_dump_json())
    detector = LocalInterruptionDetector(scorer=ConstantScorer())
    module = types.ModuleType("backchannel_test_factory")
    monkeypatch.setattr(module, "create", lambda: detector, raising=False)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    rows = await evaluate(
        argparse.Namespace(
            manifest=manifest,
            detector="backchannel_test_factory:create",
            min_interruption_duration=0.5,
            min_interruption_words=2,
            json_output=None,
        )
    )
    assert len(rows) == 4 and rows[-1].detector == "backchannel_test_factory:create"
    assert detector._closed


def test_builder_rejects_corrupt_source_before_writing_clips(tmp_path: Path) -> None:
    source_root = tmp_path / "sources"
    source_root.mkdir()
    for name in ("tts.json", "fleurs.json"):
        (source_root / name).write_bytes((DATA / "sources" / name).read_bytes())
    (source_root / "agent.wav").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="source checksum mismatch: agent"):
        build(tmp_path / "output", source_root=source_root)
    assert not (tmp_path / "output").exists()
