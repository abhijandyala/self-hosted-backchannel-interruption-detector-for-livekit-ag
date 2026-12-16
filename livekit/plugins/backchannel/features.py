"""Whisper-compatible 80-bin log mel features, using only NumPy at runtime."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import numpy.typing as npt

MODELS = Path(__file__).with_name("models")


def log_mel(audio: npt.NDArray[np.int16]) -> npt.NDArray[np.float32]:
    """16 kHz mono PCM to [1, 80, time] with Whisper's centered 25 ms STFT.

    The encoder consumes the current window only. Reflection at its right boundary
    sees no future input. A 10 ms hop and dropped last frame match Whisper preprocessing.
    """
    pcm = audio.astype(np.float32) / 32768
    if len(pcm) < 400:
        pcm = np.pad(pcm, (0, 400 - len(pcm)))
    padded = np.pad(pcm, (200, 200), mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(padded, 400)[::160][:-1]
    window = np.hanning(401)[:-1].astype(np.float32)
    power = np.abs(np.fft.rfft(frames * window, axis=1)) ** 2
    with np.load(MODELS / "mel_filters.npz") as filters:
        mel = filters["mel_80"] @ power.T
    # Float32 log10 can round the silence floor below -10 on some platforms.
    logs = np.log10(np.maximum(mel, 1e-10), dtype=np.float64)
    logs = np.maximum(logs, logs.max() - 8)
    return np.asarray((logs + 4) / 4, dtype=np.float32)[None]
