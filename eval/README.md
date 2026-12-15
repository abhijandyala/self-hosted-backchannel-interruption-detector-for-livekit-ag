# Telephony overlap evaluation

```sh
uv sync --locked
uv run python -m backchannel_eval run --detector onnx --json-output eval/results.json
uv run python -m tools.benchmark_latency --report eval/results.json
uv run python -m tools.render_results
```

This compares the trained audio classifier with annotated VAD, VAD with a word gate,
and an oracle-transcript phrase filter on the **test** partition. It builds degraded
clips from bundled sources in a temporary directory and replays them in real time,
so a clean checkout or installed wheel needs no downloads or credentials. Allow several
minutes for the 45 clips. Replay progress goes to stderr and metrics to stdout.
`results.json` contains full counts, rates, predictions, manifest hash, machine information,
and wall/thread CPU latency for complete scoring calls. These are scenario results,
not production accuracy. No source or threshold was selected using test predictions.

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

## Dataset and separation

English, Hindi and Telugu each have:

- Train: 10 natural FLEURS train recordings plus 21 synthetic examples (original voice,
  m1 and f1 variants). There are 93 training scenarios in total.
- Development: 4 natural FLEURS dev recordings plus 7 f2 synthetic examples, 33 total.
- Test: 8 natural FLEURS test recordings plus 7 m3 synthetic examples, 45 total.

The previous 24 integration fixtures are available with `--split legacy`. They are
not the held-out benchmark. Only their 21 synthetic user sources enter training;
the three legacy FLEURS test files do not. Source hashes cannot cross train/dev/test
in the classifier dataset. Tests enforce this and verify every source checksum.

FLEURS documents that train speakers differ from dev/test speakers in its
[dataset card](https://huggingface.co/datasets/google/fleurs). Selection takes the first
10/4/8 regular WAV archive members with TSV entries, independent of model predictions,
at revision `b4a42ed06e12025c42f3b4eff6338ace2fe2447a`. Metadata records the source archive,
member, transcript, split, license and SHA256 for each unmodified original recording.
There are 66 natural recordings across the classifier partitions, compared with three
in the legacy set. Three test records reuse the existing legacy source files.
The eSpeak variants are **not independent human speakers**, and every synthetic split
uses the same phrase inventory. This tests voice variation, not unseen phrase transfer.

All backchannels are synthetic. They include hmm, okay, yeah, haa, achha, avunu and sare,
including repeated acknowledgments. Synthetic commands include wait, stop, actually let
me explain, ruko, bas, meri baat suniye, aagandi, aapu and nenu chepthanu. Their labels
assume a listener acknowledging an informational monologue or deliberately taking the
floor. Natural FLEURS clips are **read-speech continuation scenarios**, assigned the
interruption label for replay; they are not conversational intent annotations.

There are no natural backchannel recordings in this release. Natural-vs-synthetic
artifacts could help the model classify read-speech interruptions. Consequently these
results cannot establish native-speaker conversational accuracy or multilingual intent
understanding, even if aggregate error rates look favorable. A representative corpus of
human acknowledgments, short commands and contextual labels is still needed. Four test
backchannels per language give very uncertain false-interruption estimates. Do not
advertise a percentage reduction in real-call interruptions from this benchmark.

Audio/transcript attribution and full CC BY 4.0 / CC0 terms are in
[the audio notice](../backchannel_eval/data/NOTICE.md). Model provenance and licenses are
in [the model card](../livekit/plugins/backchannel/models/README.md). Code is MIT licensed.

## Reproduction

```sh
uv run python -m backchannel_eval build --output /tmp/backchannel-test --split test --seed 6033
uv run python -m backchannel_eval run --manifest /tmp/backchannel-test/manifest.jsonl --detector onnx
uv run python -m backchannel_eval run --detector heuristic --split test
uv run python -m backchannel_eval run --detector heuristic --split legacy
uv run python examples/classifier.py
```

Only source audio is committed and packaged. `clips/` is disposable and ignored by git
and wheel builds. The builder verifies source hashes, resamples to 16 kHz with a 65-tap
windowed-sinc anti-aliasing filter, trims boundary silence and peak-normalizes to 24000
PCM units. The legacy silence threshold is 0.006 RMS; natural recordings use the lower
of that and 10% of peak frame RMS because some originals are very quiet.

An English agent monologue is repeated and scaled to 4% amplitude. User speech starts
at 400 ms. The mixed caller channel is filtered/resampled to 8 kHz, encoded/decoded as
G.711 mu-law, and subjected to 2% independent 20 ms packet erasures replaced by silence.
The stored WAV is decoded mono PCM16 at 8 kHz, not raw mu-law; replay upsamples it to
16 kHz. Seed 6033 plus manifest order selects per-clip PCG64 seeds. This approximates
narrowband telephony, not a complete SIP/network/AEC simulation. Models do not receive
the clean agent track.

Optional acquisition and training:

```sh
uv sync --locked --group train
uv run --group train python -m tools.prepare_classifier_data
HF_HOME=/tmp/backchannel-hf uv run --group train python -m tools.train_classifier
```

Acquisition needs network access. Training reads only train/dev sources and downloads
the frozen encoder at a pinned revision. Acquiring audio again is unnecessary when using
the checked-in sources. TTS engine builds/platforms may change synthesized bytes;
regenerating them rewrites source hashes and requires retraining and reevaluation.
The trained threshold is fixed at 0.5 and was not chosen using the test partition.

## Replay contract and metrics

`backchannel_eval.replay.replay(detector, clip, root)` creates one stream per clip. It
sends agent-start, prefix frames, overlap-start with 100 ms speech-duration lookback,
remaining frames, overlap-end, agent-end and end-input. Frames are paced every 20 ms
using absolute monotonic deadlines. Event consumption is concurrent and streams close
on success, failure or cancellation. Scoring failures fail evaluation rather than being
counted as correctly rejected acknowledgments. Agent-ended events are inconclusive and
rejected for these labeled scenarios.

False-interruption rate is interrupted backchannels / labeled backchannels.
Missed-interruption rate is undetected interruptions / labeled interruptions. Counts
and denominators are reported separately per language. Median and p95 detection delay
include only detected true interruptions, from annotated onset to event consumption.
Missing denominators or no true detections are JSON null, not zero. Delay includes VAD
onset recognition lag, executor time, model time and scheduling. CPU timing includes
feature extraction and inference, excluding session initialization; ONNX uses one
intra-op and one inter-op thread. No hard latency assertion is imposed in CI.

Baselines are deterministic simulations using the same annotations:

- `vad`: continuous annotated speech span, 500 ms minimum duration.
- `vad-words`: two-word gate with SDK 1.9.3's final-transcript fallback, which checks words
  but bypasses minimum duration, as reported in
  [#3515](https://github.com/livekit/agents/issues/3515).
- `phrase-list`: at least one word and independent phrase/filler matching inspired by
  [PR #6750](https://github.com/livekit/agents/pull/6750). Matching preserves Hindi/Telugu
  marks and consumes complete phrases/fillers longest first.

Word/phrase baselines receive the **oracle final transcript** at annotated speech end
plus 100 ms. Their accuracy and latency do not include a real STT model. The phrase
filter's zero errors on the scripted vocabulary are not evidence of multilingual speech
recognition. The VAD gate uses the entire annotated span, including internal pauses,
instead of running a VAD model on degraded audio. Baseline configuration is recorded in
JSON. `--min-interruption-duration` affects VAD; final-only STT uses the word gate.

A custom zero-argument factory is supported:

```sh
uv run python -m backchannel_eval run --detector my_detector:create_detector
```

The harness owns and closes that detector. Stream sentinels are SDK-private APIs covered
by the plugin's narrow SDK pin. `examples/classifier.py` demonstrates VAD-versus-ONNX
verdicts on held-out synthetic voices in all three languages. Run the full benchmark
before discussing delay: low false rates alone can hide missed interruptions.

## Validation

```sh
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run mypy livekit backchannel_eval tools tests examples
```

Tests block outbound sockets/HTTP, clear credentials, rebuild fixtures from sources,
validate licenses/hashes and split separation, check G.711 and anti-aliasing, exercise
baseline timing/metric denominators, and drive the actual SDK stream with the CPU model.
