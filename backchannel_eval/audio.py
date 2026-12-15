"""Small mono WAV and G.711 mu-law helpers, without platform audio dependencies."""

from __future__ import annotations

import struct
import wave
from pathlib import Path

import numpy as np
import numpy.typing as npt

PCM = npt.NDArray[np.int16]


def read_wav(path: Path) -> tuple[PCM, int]:
    """Read mono PCM16 or IEEE float32 RIFF WAV, including the FLEURS source format."""
    raw = path.read_bytes()
    if raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise ValueError(f"not a RIFF WAV: {path}")
    offset = 12
    fmt: tuple[int, int, int, int, int, int] | None = None
    data: bytes | None = None
    while offset + 8 <= len(raw):
        name, size = struct.unpack_from("<4sI", raw, offset)
        chunk = raw[offset + 8 : offset + 8 + size]
        if len(chunk) != size:
            raise ValueError(f"truncated WAV: {path}")
        if name == b"fmt " and size >= 16:
            fmt = struct.unpack_from("<HHIIHH", chunk)
        elif name == b"data":
            data = chunk
        offset += 8 + size + size % 2
    if fmt is None or data is None or fmt[1] != 1 or fmt[2] <= 0:
        raise ValueError(f"expected mono WAV: {path}")
    encoding, _, rate, _, _, bits = fmt
    if encoding == 1 and bits == 16:
        return np.frombuffer(data, dtype="<i2").astype(np.int16), rate
    if encoding == 3 and bits == 32:
        floats = np.frombuffer(data, dtype="<f4")
        if not np.all(np.isfinite(floats)):
            raise ValueError(f"non-finite WAV: {path}")
        return np.clip(floats * 32768, -32768, 32767).astype(np.int16), rate
    raise ValueError(f"unsupported WAV encoding {encoding}/{bits}: {path}")


def write_wav(path: Path, audio: PCM, rate: int) -> None:
    """Write portable little-endian mono PCM16."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as output:
        output.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        output.writeframes(audio.astype("<i2").tobytes())


def resample(audio: PCM, source_rate: int, target_rate: int) -> PCM:
    """Deterministic windowed-sinc resampling, with a 65-tap anti-aliasing filter.

    Quantized Q24 coefficients and int64 accumulation avoid random PCM dithering
    in the SDK's resampler. Input outside the signal is zero-padded. A 6% cutoff
    guard band keeps the transition below the destination Nyquist frequency.
    """
    if source_rate <= 0 or target_rate <= 0 or not len(audio):
        raise ValueError("resampling requires positive rates and nonempty audio")
    if source_rate == target_rate:
        return audio.copy()
    length = (len(audio) * target_rate + source_rate // 2) // source_rate
    output = np.empty(length, dtype=np.int16)
    taps = np.arange(-32, 33, dtype=np.int64)
    cutoff = 0.94 * min(1.0, target_rate / source_rate)
    scale = 1 << 24
    for offset in range(0, length, 4096):
        positions = np.arange(offset, min(offset + 4096, length), dtype=np.int64) * source_rate
        centers, remainder = np.divmod(positions, target_rate)
        distance = taps[None, :] - remainder[:, None] / target_rate
        window = 0.5 + 0.5 * np.cos(np.pi * np.clip(distance / 32, -1, 1))
        weights = cutoff * np.sinc(cutoff * distance) * window
        weights /= np.sum(weights, axis=1, keepdims=True)
        coefficients = np.rint(weights * scale).astype(np.int64)
        coefficients[:, 32] += scale - np.sum(coefficients, axis=1)
        indices = centers[:, None] + taps
        valid = (indices >= 0) & (indices < len(audio))
        samples = audio[np.clip(indices, 0, len(audio) - 1)].astype(np.int64) * valid
        accumulated = np.sum(samples * coefficients, axis=1)
        output[offset : offset + len(centers)] = np.clip(
            (accumulated + scale // 2) // scale, -32768, 32767
        ).astype(np.int16)
    return output


def mulaw_roundtrip(audio: PCM) -> PCM:
    """Encode and decode G.711 mu-law (bias 132, clip 32635), preserving sample count."""
    values = audio.astype(np.int32)
    sign = np.where(values < 0, 0x80, 0)
    magnitude = np.minimum(np.abs(values), 32635) + 132
    exponent = np.clip(np.floor(np.log2(magnitude)).astype(np.int32) - 7, 0, 7)
    mantissa = (magnitude >> (exponent + 3)) & 0x0F
    encoded = (~(sign | (exponent << 4) | mantissa)) & 0xFF
    decoded = (~encoded) & 0xFF
    amplitude = (((decoded & 0x0F) << 3) + 132) << ((decoded >> 4) & 7)
    result: PCM = np.where(decoded & 0x80, 132 - amplitude, amplitude - 132).astype(np.int16)
    return result


def telephony(audio: PCM, *, seed: int, packet_loss: float = 0.02) -> PCM:
    """16 kHz to 8 kHz, mu-law, seeded 20 ms packet erasures replaced by silence.

    Output is decoded 8 kHz PCM16 for easy inspection; replay upsamples to 16 kHz.
    """
    if not 0 <= packet_loss <= 1:
        raise ValueError("packet_loss must be in [0, 1]")
    output = mulaw_roundtrip(resample(audio, 16000, 8000))
    rng = np.random.Generator(np.random.PCG64(seed))
    for offset in range(0, len(output), 160):
        if rng.random() < packet_loss:
            output[offset : offset + 160] = 0
    return output
