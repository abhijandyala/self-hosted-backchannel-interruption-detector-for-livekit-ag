"""Optional source regeneration: uv run --with espeakng-loader==0.2.4 python tools/synthesize_sources.py.

Only the source author needs this dependency. The offline builder uses committed WAVs.
Synthetic text and generated audio are dedicated to CC0-1.0 by this project.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np

from backchannel_eval.audio import write_wav

ROOT = Path(__file__).resolve().parents[1] / "backchannel_eval/data/sources"


def main(*, expanded: bool = False) -> None:
    """Render fixed utterances through eSpeak NG's synchronous retrieval API."""
    import espeakng_loader

    lib = espeakng_loader.load_library()
    lib.espeak_Initialize.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
    lib.espeak_SetVoiceByName.argtypes = [ctypes.c_char_p]
    lib.espeak_Synth.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_uint,
        ctypes.c_int,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    # eSpeak's native path buffer cannot hold long workspace paths on macOS.
    data_link = Path(tempfile.mkdtemp(prefix="bc-espeak-")) / "data"
    data_link.symlink_to(espeakng_loader.get_data_path(), target_is_directory=True)
    rate = lib.espeak_Initialize(2, 0, str(data_link).encode(), 0)
    if rate <= 0:
        raise RuntimeError("eSpeak initialization failed")
    callback_type = ctypes.CFUNCTYPE(
        ctypes.c_int, ctypes.POINTER(ctypes.c_short), ctypes.c_int, ctypes.c_void_p
    )
    chunks: list[bytes] = []

    def callback(samples: ctypes._Pointer[ctypes.c_short], count: int, events: int) -> int:
        if count:
            chunks.append(ctypes.string_at(samples, count * 2))
        return 0

    callback_handle = callback_type(callback)
    lib.espeak_SetSynthCallback(callback_handle)
    texts = {
        "en": (
            ["hmm", "okay", "yeah", "okay okay okay"],
            ["wait", "stop", "actually let me explain"],
        ),
        "hi": (["हम्म", "हाँ", "अच्छा", "हाँ हाँ हाँ"], ["रुको", "बस", "मेरी बात सुनिए"]),
        "te": (["హ్మ్", "అవును", "సరే", "అవును అవును అవును"], ["ఆగండి", "ఆపు", "నేను చెప్తాను"]),
    }
    records: list[dict[str, object]] = []
    for language, groups in texts.items():
        for label, phrases in zip(("backchannel", "interruption"), groups, strict=True):
            for index, text in enumerate(phrases):
                identifier = f"tts-{language}-{label}-{index}"
                records.append(render(lib, chunks, rate, language, text, identifier, label))
    records.append(
        render(
            lib,
            chunks,
            rate,
            "en",
            "Let me describe the available appointments. "
            "We have several options this week. Please listen to the details.",
            "agent",
            "agent",
        )
    )
    if expanded:
        expanded_records: list[dict[str, object]] = []
        for language, groups in texts.items():
            for split, voices in (("train", ("m1", "f1")), ("dev", ("f2",)), ("test", ("m3",))):
                for voice in voices:
                    for label, phrases in zip(("backchannel", "interruption"), groups, strict=True):
                        for index, text in enumerate(phrases):
                            identifier = f"voice-{language}-{split}-{voice}-{label}-{index}"
                            record = render(
                                lib,
                                chunks,
                                rate,
                                language,
                                text,
                                identifier,
                                label,
                                voice=f"{language}+{voice}",
                            )
                            record.update(split=split, kind="synthetic", voice=voice)
                            expanded_records.append(record)
        (ROOT / "voices.json").write_text(
            json.dumps(expanded_records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    lib.espeak_Terminate()
    (ROOT / "tts.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def render(
    lib: ctypes.CDLL,
    chunks: list[bytes],
    rate: int,
    language: str,
    text: str,
    identifier: str,
    label: str,
    *,
    voice: str | None = None,
) -> dict[str, object]:
    """Synthesize one labeled source and record its content hash."""
    if lib.espeak_SetVoiceByName((voice or language).encode()) != 0:
        raise RuntimeError(f"missing voice: {language}")
    lib.espeak_SetParameter(1, 170, 0)  # words per minute
    chunks.clear()
    encoded = text.encode() + b"\0"
    if lib.espeak_Synth(encoded, len(encoded), 0, 1, 0, 1, None, None) != 0:
        raise RuntimeError(f"synthesis failed: {identifier}")
    lib.espeak_Synchronize()
    path = ROOT / f"{identifier}.wav"
    write_wav(path, np.frombuffer(b"".join(chunks), dtype=np.int16), rate)
    return {
        "id": identifier,
        "language": language,
        "label": label,
        "path": path.name,
        "transcript": text,
        "license": "CC0-1.0",
        "attribution": "livekit-plugins-backchannel contributors; synthetic eSpeak NG speech",
        "source_url": "https://github.com/espeak-ng/espeak-ng",
        "generator": "espeakng-loader==0.2.4; rate=170; default pitch/amplitude",
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


if __name__ == "__main__":
    main()
