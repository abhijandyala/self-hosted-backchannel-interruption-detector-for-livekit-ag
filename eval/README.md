# Telephony overlap evaluation

Run from a clean checkout after `uv sync --locked`:

```sh
uv run python -m backchannel_eval run --detector heuristic
uv run python -m backchannel_eval run --detector heuristic --json-output /tmp/results.json
```

All three gate baselines and the selected audio detector run on the same 24 clips.
Replay takes about one minute because frames are paced in real time. Progress goes to
stderr; the per-language metrics table goes to stdout. The command downloads nothing
and needs no credentials. `results.json` is a recorded run, not a claimed production
benchmark. Rerun to measure delays on your own machine.

## Dataset and labels

The bundled dataset lives in `backchannel_eval/data/` so a built wheel can run the same
command from outside this checkout. It contains 8 scenarios per language (English, Hindi,
Telugu): 4 acknowledgments and 4 interruptions. Each language has one synthetic user
voice and one natural FLEURS recording. There are no train/test partitions or claimed
held-out speakers. This is a small integration/evaluation set, not training data or a
representative estimate of SIP traffic.

Synthetic acknowledgments include hmm, okay, yeah, haa, achha, avunu and sare, plus repeated
acknowledgments. Scripted interruptions include wait, stop, actually let me explain, ruko,
bas, meri baat suniye, aagandi, aapu and nenu chepthanu. Native-script transcripts are in
the source metadata. Labels assume the agent is giving an informational monologue: the
listener is either acknowledging or deliberately taking the floor. The natural FLEURS
sentences are scripted continuation barge-ins; the recordings themselves are read speech,
not labeled conversational interruptions. Native-speaker validation of these synthetic
pronunciations and a larger conversational corpus are still needed.

Google FLEURS supplies openly licensed speech for all three languages at a pinned,
publicly downloadable revision, in place of gated Common Voice or Indic corpus downloads.
Original recordings, source archive member names, transcripts, versions and SHA256 hashes
are checked in. See [the audio notice](../backchannel_eval/data/NOTICE.md) for attribution,
per-source license records and full CC BY 4.0 / CC0 license texts. Code remains MIT licensed.

Each line of `manifest.jsonl` is a validated scenario with:

- `clip`, `language` (`en|hi|te`), `label` (`backchannel|interruption`), `sha256`.
- `speech_onset`, `speech_end`, and `transcript_at`, in seconds on the audio clock.
- `transcript`, `sources`, `license`, `seed`, and `packet_loss`.

The manifest loader rejects missing/corrupt audio, duplicate paths, path traversal,
nonfinite or misordered times, and audio that does not cover the annotations. Onset and
end are recipe annotations from trimmed source boundaries, not hand-aligned phonemes.

## Rebuilding and inspecting audio

```sh
uv run python -m backchannel_eval build --output /tmp/backchannel-eval --seed 6033
uv run python -m backchannel_eval run --manifest /tmp/backchannel-eval/manifest.jsonl
```

The builder verifies every source hash. It resamples each source to 16 kHz with a
65-tap windowed-sinc anti-aliasing filter, trims silence at a fixed 10 ms RMS threshold,
and peak-normalizes it to 24000 PCM units. Agent speech is repeated to cover the clip,
scaled to 4% amplitude, and mixed with user speech after a 400 ms prefix. This represents
residual agent leakage into a caller channel; the detector does not receive the clean
agent playback track. The agent monologue is English in every fixture.

The mix is filtered/resampled to 8 kHz, encoded/decoded as G.711 mu-law, and subjected to
2% independent 20 ms packet erasures replaced by silence. It is stored as mono PCM16 WAV
at 8 kHz, so ordinary players can inspect it. The replay resamples that decoded signal to
16 kHz. It is not a raw mu-law WAV. Seed 6033 plus manifest order selects per-clip PCG64
seeds; no random dithering is used. The offline builder reproduces checked hashes.
This chain approximates narrowband telephony, not a full SIP/network/AEC simulation.

Source acquisition is separate and optional:

```sh
uv run python tools/fetch_fleurs.py
uv run --with espeakng-loader==0.2.4 python tools/synthesize_sources.py
```

FLEURS acquisition streams pinned archives until the named member and verifies its hash
before writing. Synthetic regeneration needs the pinned TTS loader and can differ between
engine builds/platforms; it rewrites its source hashes. Exact fixture reconstruction uses
the committed source WAVs, not regenerated TTS. No corpus or TTS package is needed by the
builder, benchmark, or CI.

## Replay contract and metrics

`backchannel_eval.replay.replay(detector, clip, root)` accepts any object with `stream()`
returning an SDK `InterruptionStreamBase` and async `aclose()`. It creates an independent
stream per clip, sends agent-start, prefix frames, overlap-start with 100 ms
`speech_duration` lookback, remaining frames, overlap-end, agent-end, and `end_input()`.
Frames arrive every 20 ms using absolute monotonic deadlines. It consumes events
concurrently and closes each stream even on failure. An agent-ended verdict is
inconclusive and rejected for these labeled scenarios. Scoring errors fail the run;
they are never counted as correctly rejected acknowledgments.

For a custom detector, provide an importable zero-argument factory returning that object:

```sh
uv run python -m backchannel_eval run --detector my_detector:create_detector
```

For a custom scorer, the factory can return
`LocalInterruptionDetector(scorer=YourScorer())`. A remote factory may need its own
credentials; only the bundled heuristic is guaranteed credential-free. The harness owns
and closes the returned detector. The stable integration API is the Python replay
function; stream sentinels remain private SDK APIs pinned by the plugin's version range.

False-interruption rate is interrupted backchannels / labeled backchannels.
Missed-interruption rate is undetected interruptions / labeled interruptions. Counts and
denominators are printed alongside rates for each language. Median and p95 delay include
only detected true interruptions, measured from annotated onset to event consumption on
a monotonic clock. They include VAD recognition lag, model/executor time and scheduling.
An absent denominator or no detections is `n/a` (JSON `null`), never zero. Latency is
wall-clock and may vary under load; this pass does not measure per-window CPU latency.

Gate baselines are deterministic simulations, not executions of VAD/STT models:

- `vad`: annotated continuous speech span with a 500 ms minimum duration.
- `vad-words`: VAD with a two-word STT gate and the SDK's final-transcript fallback.
  In SDK 1.9.3, `on_final_transcript` calls `_interrupt_by_audio_activity` directly, which
  checks words but not `min_duration`. A short utterance can therefore interrupt when
  its final transcript arrives, as reported in
  [#3515](https://github.com/livekit/agents/issues/3515). With final-only transcripts,
  this baseline decides at `transcript_at`, independently of the duration threshold.
- `phrase-list`: the same final-transcript path, at least one word, and independent
  phrase/filler matching inspired by
  [PR #6750](https://github.com/livekit/agents/pull/6750). It consumes complete phrases
  and fillers, longest first. Hindi/Telugu marks are preserved. The
  matcher supports partial phrase prefixes, but this fixture release supplies final
  transcripts only.

Word/phrase baselines get the oracle final transcript only 100 ms after annotated speech
end. They include this availability delay and do not represent an actual STT model's
accuracy or latency. Their zero phrase errors on scripted acknowledgments should not be
read as a multilingual recognition result. Word splitting uses Unicode-aware whitespace
words, not every language-specific SDK tokenizer. The audio-only duration gate uses the
entire annotated span, including internal pauses, rather than running a VAD on the
degraded audio.
Use `--min-interruption-duration` and `--min-interruption-words` to configure the gate
baselines. Under this final-only STT schedule, the duration flag affects only `vad`;
STT baselines use the SDK's final-transcript fallback described above. These flags do not
tune the selected stream detector; set its options in a custom factory. Phrase filtering
always uses at least one word.

## Hermetic validation and demo

```sh
uv run pytest tests/test_eval.py
uv run ruff check .
uv run ruff format --check .
uv run mypy livekit backchannel_eval tools tests examples
```

Tests rebuild all fixtures, verify source attribution/hashes and balance, check mu-law
reference values and anti-aliasing, exercise gate timing and metric denominators, and
replay a small multilingual subset through the actual local stream. The suite's existing
network/credential blockers apply to the new tests too. CI runs the complete hermetic
suite and lint/type checks on Python 3.10 through 3.13.

For a demo, run the benchmark, inspect a short acknowledgment and a long natural clip
from `backchannel_eval/data/clips/` in an audio player, then rebuild to `/tmp` and rerun.
Compare the printed error counts before discussing delay: a detector that misses most
interruptions can look good on false-interruption rate alone. The M1 heuristic is an
intentional placeholder and is not expected to beat the phrase baseline; training and
representative held-out evaluation belong to Milestone 3.
