# Local backchannel detector for LiveKit Agents

A standalone, CPU-only interruption detector for self-hosted LiveKit Agents. It implements
the SDK's adaptive interruption stream protocol without LiveKit Cloud credentials or a
network inference service. Milestone 1 supplies the integration and a replaceable
**duration/energy heuristic**. Milestone 2 adds a bundled Hindi/Telugu/English telephony
eval set and replay harness. This is not a trained multilingual classifier.

Self-hosted SIP users report short Hindi and Telugu acknowledgments cutting off agents
under VAD-only interruption ([#6033](https://github.com/livekit/agents/issues/6033)).
Related requests discuss pluggable interruption detection
([#7105](https://github.com/livekit/agents/issues/7105),
[#8460](https://github.com/livekit/agents/issues/8460)). This project establishes the local
protocol implementation needed to evaluate that problem. No accuracy claim is made yet.
Use LiveKit Cloud adaptive interruption when that deployment option fits your application.

## Setup

Requires Python 3.10 to 3.13 and [uv](https://docs.astral.sh/uv/).

```sh
uv sync --locked
uv run python examples/console.py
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

async with backchannel.LocalInterruptionDetector(threshold=0.5) as detector:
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

async with backchannel.LocalInterruptionDetector() as detector:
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
uses private SDK integration points and needs review on every SDK upgrade. Once an SDK
supports the detector-instance hook proposed in
[PR #8410](https://github.com/livekit/agents/pull/8410), that hook should replace the shim.

## Scoring and tuning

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

The heuristic cannot distinguish words or languages. Long backchannels can interrupt;
short or quiet real barge-ins can be missed, and energetic prefix audio can affect scores.
The multilingual ONNX model, SIP agent and release are later milestones. The current
benchmark measures the placeholder honestly; it does not establish deployment accuracy.

## Telephony evaluation

```sh
uv run python -m backchannel_eval run --detector heuristic
uv run python -m backchannel_eval build --output /tmp/backchannel-eval --seed 6033
```

The first command prints per-language false-interruption rates, missed-interruption rates,
and median/p95 detection delay for VAD-duration, VAD-with-word-gate, phrase-list, and
the actual heuristic stream. It replays 24 bundled clips in real time, taking about one
minute, without credentials or downloads. The clips mix licensed Google FLEURS speech
and original TTS utterances with agent leakage, then apply 8 kHz resampling, G.711 mu-law,
and seeded packet loss. The builder reproduces them offline from checked source WAVs.

This is a small, scripted fixture set. VAD/STT gate baselines use annotated boundaries and
oracle final transcripts, not live recognition models. The heuristic misses many true
interruptions; low false-interruption rates alone are not evidence of a better detector.
See [the evaluation guide](eval/README.md) for data licensing, label assumptions, baseline
settings, metric definitions, custom detector factories, replay details and demo steps.
[The recorded run](eval/results.json) includes per-clip predictions and the manifest hash.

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
The eval tests additionally rebuild the corpus, validate telephony processing, and replay
a multilingual fixture subset. CI runs the hermetic suite on Python 3.10 through 3.13.
Run the console command above to demonstrate the event contract without services.

MIT licensed. This is an independent plugin, not an official LiveKit release.
