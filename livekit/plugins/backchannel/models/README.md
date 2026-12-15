# Experimental local backchannel classifier

`classifier.onnx` is a frozen multilingual Whisper-tiny encoder plus a trained logistic
interruption head over temporal mean and standard deviation of encoder embeddings.
There is no ASR decoder, transcript input or network inference. Linear weights are
per-channel int8; convolutions and other operations remain float32. The graph is
11,735,259 bytes. `OnnxScorer` runs it with ONNX Runtime's CPU provider, one inference
thread, in the detector's executor. It accepts at most three seconds of 16 kHz PCM.

## Provenance and license

The encoder weights come from
[`openai/whisper-tiny`](https://huggingface.co/openai/whisper-tiny) at revision
`169d4a4341b33bc18d8881c4b69c2e104e1cc0af`. The original OpenAI Whisper implementation
and weights are MIT licensed; its copyright/license is preserved in `ENCODER_LICENSE`.
The Hugging Face conversion's model card declares Apache 2.0; that license is also
included as `APACHE-2.0.txt`. The mel filter asset comes from OpenAI Whisper tag
`v20240930` (`whisper/assets/mel_filters.npz`) under the original MIT license.
The encoder operations in the exporter implement its four-layer, six-head architecture
with positional embeddings sliced to the available input length. Short-window use is
an adaptation of an encoder trained with longer audio context.

The new head and exporter are MIT licensed by this project's contributors. The training
audio is CC0 original synthetic speech and CC BY 4.0 Google FLEURS read speech; source
attribution, exact acquisition URLs, member paths and SHA256 hashes are retained under
`backchannel_eval/data/sources/` and its `NOTICE.md`. No upstream author endorses this model.
`provenance.json` records the encoder checkpoint hash, model hash, training/dev source
IDs, generated manifest hashes, seed, dependency versions and optimizer configuration.

## Training

```sh
uv sync --locked --group train
HF_HOME=/tmp/backchannel-hf uv run --group train python -m tools.train_classifier
```

`tools/train_classifier.py` reads the 93 train and 33 development scenarios only. Features
are collected at fixed 0.6, 0.8, 1.0, 1.3, 1.8, 2.4 and 3.0 second prefix lengths, truncated
at speech end, with the same 400 ms agent prefix and telephony degradation as replay.
Embedding statistics are standardized using training statistics. A balanced binary
cross-entropy loss fits a linear head with 300 full-batch AdamW steps, learning rate 0.01,
weight decay 0.1 and seed 6033. The encoder is frozen. Threshold 0.5 is fixed before test
replay; development prefix accuracy is diagnostic, not a conversational metric.
Only MatMul/Gemm weights are dynamically quantized, avoiding unsupported int8 convolution
operators on some CPU builds. No training packages are runtime dependencies.

## Output and limits

The head produces one window probability. `OnnxScorer` assigns it to each energetic
25 ms frame (RMS at least 0.02), assigning zero to other complete frames. This preserves
the SDK's nth-highest aggregation and live threshold/min-duration tuning, but the
probabilities are weakly supervised window decisions, not individually calibrated
frame labels. A word can change meaning with context, and probability 0.8 does not mean
an 80% calibrated chance of a conversational interruption.

The held-out test set adds natural read speech from FLEURS test speakers but has only
synthetic backchannels and shares the phrase inventory across synthetic voice variants.
It does not establish generalization to natural acknowledgments, accents, unseen phrases,
noise or spontaneous SIP calls. Natural-vs-synthetic artifacts can affect classification.
Do not claim production multilingual intent accuracy from these numbers. See
[the evaluation report](../../../../eval/README.md) for denominators and all baselines.
No weights were uploaded and no external model repository or publishing credential is
required. The model is bundled to keep inference credential-free and reproducible.
