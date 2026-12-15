"""Validated, content-addressed fixture manifests and deterministic overlap construction."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .audio import PCM, read_wav, resample, telephony, write_wav

DATA = Path(__file__).with_name("data")
DEFAULT_SEED = 6033


class Clip(BaseModel):
    """One single-overlap scenario. All times are seconds on the clip's audio clock."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    clip: str
    language: Literal["en", "hi", "te"]
    label: Literal["backchannel", "interruption"]
    speech_onset: float = Field(ge=0, allow_inf_nan=False)
    speech_end: float = Field(gt=0, allow_inf_nan=False)
    transcript: str = Field(min_length=1)
    transcript_at: float = Field(gt=0, allow_inf_nan=False)
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    sources: list[str] = Field(min_length=1)
    license: Literal["CC0-1.0", "CC-BY-4.0"]
    seed: int
    split: Literal["legacy", "train", "dev", "test"] = "legacy"
    kind: Literal["synthetic", "natural-read"] = "synthetic"
    packet_loss: float = Field(ge=0, le=1, allow_inf_nan=False)

    @model_validator(mode="after")
    def ordered_times(self) -> Clip:
        """Reject impossible overlap or transcript annotations."""
        if self.speech_end <= self.speech_onset or self.transcript_at < self.speech_end:
            raise ValueError("expected onset < end <= transcript_at")
        return self


def digest(path: Path) -> str:
    """SHA256 for reproducible input and output validation."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def safe_path(root: Path, relative: str) -> Path:
    """Resolve manifest paths within their dataset directory."""
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"path escapes dataset: {relative}")
    return path


def load_manifest(path: Path) -> list[Clip]:
    """Validate metadata, hashes, audio format and temporal bounds before evaluation."""
    clips = [Clip.model_validate_json(line) for line in path.read_text().splitlines() if line]
    if not clips or len({clip.clip for clip in clips}) != len(clips):
        raise ValueError("manifest must be nonempty with unique clip paths")
    for clip in clips:
        audio_path = safe_path(path.parent, clip.clip)
        if digest(audio_path) != clip.sha256:
            raise ValueError(f"checksum mismatch: {clip.clip}")
        audio, rate = read_wav(audio_path)
        if rate != 8000 or clip.transcript_at > len(audio) / rate:
            raise ValueError(f"expected 8 kHz audio covering annotations: {clip.clip}")
    return clips


class Source(BaseModel):
    """Provenance of an unmodified source WAV; extras preserve acquisition details."""

    model_config = ConfigDict(extra="allow")
    id: str
    language: Literal["en", "hi", "te"]
    path: str
    transcript: str
    label: Literal["backchannel", "interruption", "agent"] = "interruption"
    license: Literal["CC0-1.0", "CC-BY-4.0"]
    sha256: str
    split: Literal["train", "dev", "test"] = "train"
    kind: Literal["synthetic", "natural-read"] = "synthetic"


def _trimmed_source(source: Source, root: Path) -> PCM:
    path = safe_path(root, source.path)
    if digest(path) != source.sha256:
        raise ValueError(f"source checksum mismatch: {source.id}")
    audio, rate = read_wav(path)
    audio = resample(audio, rate, 16000)
    # Remove leading/trailing silence using a fixed 10 ms RMS threshold, not a learned VAD.
    size = len(audio) // 160 * 160
    rms = np.sqrt(np.mean((audio[:size].reshape(-1, 160).astype(np.float64) / 32768) ** 2, 1))
    # FLEURS includes very quiet recordings. A relative threshold preserves their
    # speech instead of rejecting a valid source before peak normalization.
    cutoff = min(0.006, float(rms.max()) * 0.1) if source.kind == "natural-read" else 0.006
    active = np.flatnonzero(rms >= max(cutoff, 1 / 32768))
    if not len(active):
        raise ValueError(f"silent source: {source.id}")
    audio = audio[active[0] * 160 : (active[-1] + 1) * 160]
    result: PCM = np.clip(
        audio.astype(np.float64) * (24000 / np.max(np.abs(audio.astype(np.int32)))), -32768, 32767
    ).astype(np.int16)
    return result


def build(
    output: Path,
    *,
    source_root: Path = DATA / "sources",
    seed: int = DEFAULT_SEED,
    split: Literal["legacy", "train", "dev", "test"] = "legacy",
) -> Path:
    """Build all fixtures offline from checked sources using a pinned PCG64 seed.

    Source annotations assume a listener acknowledging an informational monologue,
    or deliberately taking the floor. Natural FLEURS sentences are continuation
    barge-ins, not recordings of spontaneous conversational intent.
    """
    filenames = (
        ("tts.json", "fleurs.json")
        if split == "legacy"
        else ("tts.json", "voices.json", "natural.json")
    )
    sources = [
        Source.model_validate(row)
        for filename in filenames
        for row in json.loads((source_root / filename).read_text())
    ]
    agent = next(source for source in sources if source.id == "agent")
    agent_audio = _trimmed_source(agent, source_root)
    output.mkdir(parents=True, exist_ok=True)
    records: list[Clip] = []
    selected = [
        s for s in sources if s.label != "agent" and (split == "legacy" or s.split == split)
    ]
    for index, source in enumerate(selected):
        user = _trimmed_source(source, source_root)
        onset = 6400  # 400 ms of agent-only prefix
        # Final-only oracle transcript arrives 100 ms after speech end.
        total = onset + len(user) + 3200
        mixed = np.resize(agent_audio, total).astype(np.float64) * 0.04
        mixed[onset : onset + len(user)] += user
        mixed_pcm = np.clip(mixed, -32768, 32767).astype(np.int16)
        clip_seed = seed + index
        audio = telephony(mixed_pcm, seed=clip_seed)
        name = f"clips/{source.id}.wav"
        path = output / name
        write_wav(path, audio, 8000)
        records.append(
            Clip(
                clip=name,
                language=source.language,
                label=source.label,
                speech_onset=onset / 16000,
                speech_end=(onset + len(user)) / 16000,
                transcript=source.transcript,
                transcript_at=(onset + len(user)) / 16000 + 0.1,
                sha256=digest(path),
                sources=[source.id, agent.id],
                license=source.license,
                seed=clip_seed,
                packet_loss=0.02,
                split=split,
                kind=source.kind,
            )
        )
    manifest = output / "manifest.jsonl"
    manifest.write_text("".join(row.model_dump_json() + "\n" for row in records), encoding="utf-8")
    return manifest
