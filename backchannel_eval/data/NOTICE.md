# Audio provenance and licenses

The repository's MIT license applies to code. Audio and transcripts have the licenses
below, recorded per source in `sources/tts.json`, `sources/voices.json`, `sources/fleurs.json` and `sources/natural.json` and per derived
clip in `manifest.jsonl`. Full license texts are in `licenses/`.

## Google FLEURS

FLEURS, Google, 2022, Alexis Conneau et al., *FLEURS: Few-shot Learning Evaluation of
Universal Representations of Speech*. Source dataset:
https://huggingface.co/datasets/google/fleurs/tree/b4a42ed06e12025c42f3b4eff6338ace2fe2447a

The dataset card declares CC BY 4.0:
https://huggingface.co/datasets/google/fleurs/blob/b4a42ed06e12025c42f3b4eff6338ace2fe2447a/README.md
License: https://creativecommons.org/licenses/by/4.0/

We redistribute 22 unmodified recordings per language (10 train, 4 dev, 8 test),
including the three legacy test recordings for English (en_us), Hindi (hi_in), and Telugu
(te_in), with their transcripts. Exact archive URLs, member paths, revision,
and SHA256 hashes are in `sources/fleurs.json` and `sources/natural.json`. Derived clips
are generated rather than committed and are **modified**:
silence trimmed, peak normalized, mixed with synthetic agent leakage, resampled, mu-law
encoded/decoded, and subjected to packet loss. Those clips remain CC BY 4.0. No endorsement
by Google or the original speakers is implied.

## Synthetic speech

The contributors to livekit-plugins-backchannel dedicate the original scripted text,
synthetic user speech, and synthetic agent speech to the public domain under CC0 1.0:
https://creativecommons.org/publicdomain/zero/1.0/

The synthesis engine is eSpeak NG, obtained through `espeakng-loader==0.2.4`:
https://github.com/espeak-ng/espeak-ng
https://pypi.org/project/espeakng-loader/0.2.4/

No engine binary or voice database is distributed here. eSpeak NG is GPL licensed;
the GPL does not automatically apply to generated output. These WAVs contain original
scripted phrases, not material copied from the engine's source. Source WAVs, transcripts,
generator options and hashes are in `sources/tts.json` and `sources/voices.json`.
Additional voice variants m1/f1 are training sources, f2 development and m3 test. Derived TTS-only mixes are CC0.

Preserve the manifest, source metadata and this notice when redistributing the dataset.
