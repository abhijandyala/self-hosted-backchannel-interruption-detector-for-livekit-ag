# Local backchannel detector for LiveKit Agents

A community plugin for self-hosted LiveKit Agents, independent of LiveKit and not an
official LiveKit package. It implements the adaptive interruption stream protocol without
Cloud credentials or network inference. The experimental classifier combines a frozen
multilingual Whisper-tiny encoder with a trained interruption head, exported as an
11.7 MB ONNX model and bundled for CPU-only inference. The original duration/energy
heuristic remains available as the integration default; explicitly select `OnnxScorer`.

Self-hosted SIP users report short Hindi and Telugu acknowledgments cutting off agents
under VAD-only interruption ([#6033](https://github.com/livekit/agents/issues/6033)).
Related requests discuss pluggable interruption detection
([#7105](https://github.com/livekit/agents/issues/7105),
[#8460](https://github.com/livekit/agents/issues/8460)). The replay harness compares the
local classifier with VAD and an oracle-transcript phrase filter.
The held-out scenarios are an experiment, not evidence of conversational deployment accuracy.
Use LiveKit Cloud adaptive interruption when that deployment option fits your application.

## Setup

Requires Python 3.10 to 3.13 and [uv](https://docs.astral.sh/uv/).

```sh
uv sync --locked
uv run python examples/console.py
uv run python examples/classifier.py
```

The console demo needs no microphone, downloaded model, provider key, LiveKit server or
Cloud credential. It replays synthetic PCM through the actual SDK stream. Expected output:

```text
short acknowledgment: backchannel
sustained speech: interruption
agent finishes during overlap: agent_ended
```

These are protocol checks, not speech recognition or language accuracy demonstrations.

## Usage

```python
from livekit.plugins import backchannel

async with backchannel.LocalInterruptionDetector(
    scorer=backchannel.OnnxScorer(), threshold=0.5
) as detector:
    stream = detector.stream()
    # AudioRecognition normally sends the agent/overlap boundaries and mono 16 kHz PCM.
    # Consume stream events with `async for event in stream`.
    # ...
    await stream.aclose()
```

SDK 1.9.3 exposes interruption mode as a string, not a detector instance. Install the
explicit compatibility shim before creating sessions:

```python
from livekit.agents import AgentSession, TurnHandlingOptions
from livekit.plugins import backchannel

async with backchannel.LocalInterruptionDetector(scorer=backchannel.OnnxScorer()) as detector:
    with backchannel.install(detector):
        session = AgentSession(
            # Supply your own STT, LLM, TTS and VAD here.
            turn_handling=TurnHandlingOptions(interruption={"mode": "adaptive"}),
        )
        # Start/use the session, then close it before leaving these contexts.
        await session.aclose()
```

The session still needs a VAD and either STT or a compatible realtime configuration.
Text-only, manual turns, disabled interruptions, and explicit `vad` mode retain the SDK's
original behavior. The shim preserves the original resolver's checks and replaces only
its constructor through an isolated function namespace. It never changes the exported
`inference.AdaptiveInterruptionDetector` class. Installation is process-wide, reversible,
and rejects double installation. The package pins `livekit-agents>=1.9.3,<1.9.4`; forcing
another version logs a warning, and an unrecognized resolver fails installation. This
uses private SDK integration points and needs review on every SDK upgrade. PR #8410 was
still open when checked on December 15, 2026. The pin does not claim
to include its custom detector hook. Once an SDK supports the detector-instance hook in
[PR #8410](https://github.com/livekit/agents/pull/8410), that hook should replace the shim.

## Scoring and tuning

`OnnxScorer` uses one CPU inference thread, a frozen speech encoder and a trained logistic
head over temporal embedding statistics. Its window probability is assigned to energetic
25 ms frames; these are weakly supervised scores, not phoneme-aligned intent labels.
The fixed threshold is 0.5. See [the model card](livekit/plugins/backchannel/models/README.md)
for training, provenance, licensing and limitations.

`DurationEnergyScorer` emits probabilities for complete 25 ms frames. By default, it marks
an energetic run of 600 ms with a high score. The detector requires the nth-highest score
to reach `threshold`, where n comes from `min_interruption_duration`. Tune live streams:

```python
detector.update_options(threshold=0.7, min_interruption_duration=0.1)
```

Implement `Scorer.score(audio, *, sample_rate)` to replace the heuristic. Return a one-dimensional
`numpy.float32` array with one probability in [0, 1] per complete 25 ms frame. Input is
read-only mono int16 PCM, including the SDK's prefix. Scorers run in an executor, must be
thread-safe, and should finish promptly. A timeout or cancellation discards their result;
Python cannot stop an already-running worker thread. Exceptions and invalid output emit a
terminal `InterruptionDetectionError(recoverable=False)`, which the SDK uses to fall back
to VAD. The stream propagates the underlying exception to consumers as the SDK does.

The SDK base handles agent/overlap sentinels, prefix shifting, bounded audio history,
100 ms batches, backchannel/agent-ended events, metrics and trace attributes. Local
results are registered before a boundary can invalidate them, so late results cannot
interrupt a later utterance. Like the hosted implementation, an overlap ending before
inference finishes emits its boundary event immediately, without waiting for a score.
`flush()` is the SDK's no-op segment marker; `end_input()` drains queued windows, while
`aclose()` cancels processing. Close detectors you own. The SDK base requires an HTTP
session even for a local stream; it makes no requests and is closed with the streams.

The heuristic cannot distinguish words or languages. The ONNX head learns from audio,
but acknowledgment examples are synthetic and the natural recordings are read-speech
continuation scenarios. Neither scorer establishes conversational intent recognition.
Long acknowledgments, short commands, noise, accents and unexpected agent leakage still
need evaluation with native-speaker labels. Keep VAD fallback and monitor real calls.

## Telephony evaluation

```sh
uv run python -m backchannel_eval run --detector onnx --json-output eval/results.json
uv run python -m backchannel_eval run --detector heuristic
uv run python -m backchannel_eval build --output /tmp/backchannel-eval --split test --seed 6033
```

The default test split has 45 held-out scenarios: 8 natural FLEURS recordings and 7
synthetic utterances per language. The original 24 fixtures remain available with
`--split legacy`. Training uses separate natural train recordings and synthetic voices;
test sources are excluded from training and development. FLEURS documents separate
train versus dev/test speakers. eSpeak voice variants are not independent human speakers.
Only source WAVs are committed. All degraded clips are generated into a temporary directory
before replay, including from an installed wheel, so package directories stay read-only.

Clips mix user speech with agent leakage and apply 8 kHz resampling, G.711 mu-law and
seeded packet loss. VAD/STT gates use annotated boundaries and oracle final transcripts,
not live VAD/STT models. Acknowledgment false-interruption rates therefore describe
synthetic voices only. See [the evaluation guide](eval/README.md) for results, per-language
counts, baseline assumptions and demo steps. [The recorded report](eval/results.json)
includes predictions, input hashes, CPU timing and machine information.

<!-- benchmark:start -->

Held-out scenario results. False rates use 4 synthetic acknowledgments per language;
miss rates use 11 interruptions (8 natural read recordings, 3 synthetic commands).
The phrase filter receives oracle transcripts. This is not conversational accuracy.

| Detector | Language | False interruptions | Missed interruptions | Median / p95 delay (ms) |
| --- | --- | --- | --- | --- |
| vad | en | 1/4 (25.0%) | 2/11 (18.2%) | 500 / 500 |
| vad | hi | 1/4 (25.0%) | 2/11 (18.2%) | 500 / 500 |
| vad | te | 1/4 (25.0%) | 1/11 (9.1%) | 500 / 500 |
| phrase-list | en | 0/4 (0.0%) | 0/11 (0.0%) | 4810 / 10905 |
| phrase-list | hi | 0/4 (0.0%) | 0/11 (0.0%) | 8110 / 15550 |
| phrase-list | te | 0/4 (0.0%) | 0/11 (0.0%) | 5930 / 12100 |
| onnx | en | 0/4 (0.0%) | 0/11 (0.0%) | 206 / 408 |
| onnx | hi | 0/4 (0.0%) | 0/11 (0.0%) | 206 / 307 |
| onnx | te | 0/4 (0.0%) | 0/11 (0.0%) | 206 / 305 |

CPU scoring p95: 5.72 ms wall time, 5.08 ms thread CPU time across 82 windows (features plus ONNX, up to 3 seconds of history).
Measured on macOS-26.5.1-arm64-arm-64bit, Python 3.12.13.
Timing is machine-dependent. See `eval/results.json` for full rates and predictions.

Full three-second input benchmark: p95 15.61 ms wall / 14.53 ms thread CPU, 100 calls after 10 warmups.

<!-- benchmark:end -->

## Reproducing training

```sh
uv sync --locked --group train
HF_HOME=/tmp/backchannel-hf uv run --group train python -m tools.train_classifier
```

The optional training group contains PyTorch, ONNX export tools and source acquisition
packages; runtime installations do not include them. The first training run downloads
a pinned Whisper checkpoint. It fits a logistic head with a fixed seed and threshold,
quantizes linear weights to int8, and writes model provenance with source IDs and hashes.
It never reads test audio. Existing source WAVs make training reproducible without
reacquiring a corpus. No model upload, PyPI publication or external credentials are needed.

## Wheel dry run

```sh
uv build --wheel
python -m venv /tmp/backchannel-wheel
/tmp/backchannel-wheel/bin/pip install dist/livekit_plugins_backchannel-0.1.0-py3-none-any.whl
cd /tmp
/tmp/backchannel-wheel/bin/python -m backchannel_eval run --detector onnx
```

The wheel includes model weights, provenance, licenses and source audio, and excludes
generated clips. PyTorch and export dependencies are absent from runtime installations.
No PyPI publish or model upload is performed by these commands.

## Development and demo

```sh
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run mypy livekit backchannel_eval tools tests examples
```

Tests block outbound socket connections and HTTP requests, clear provider credentials,
and drive real SDK frames/sentinels. They cover interruption, backchannel, agent-ended
metrics, prefix processing, live tuning, worker errors, cancellation and stale results.
Classifier tests validate CPU-only inference, immutable/concurrent inputs, weight integrity,
executor scheduling and train/test separation. Eval tests rebuild the corpus, validate
telephony processing, and replay a multilingual fixture subset. CI runs the hermetic
suite on Python 3.10 through 3.13.
Run `examples/console.py` for the heuristic protocol check and `examples/classifier.py`
for actual audio/model before-and-after replay.

MIT licensed. This is an independent plugin, not an official LiveKit release.
