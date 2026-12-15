"""Train/export the frozen Whisper-tiny encoder plus an utterance-level logistic head.

uv run --group train python -m tools.train_classifier
Downloads only the pinned encoder on the first run. Never reads test audio or labels.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from onnxruntime.quantization import QuantType, quantize_dynamic  # type: ignore[import-untyped]
from safetensors.torch import load_file
from torch import Tensor, nn
from torch.nn import functional as F

from backchannel_eval.audio import read_wav, resample
from backchannel_eval.dataset import build, digest, load_manifest
from livekit.plugins.backchannel.features import MODELS, log_mel

REVISION = "169d4a4341b33bc18d8881c4b69c2e104e1cc0af"
SEED = 6033


class Encoder(nn.Module):
    """Whisper-tiny encoder with variable positional length and explicit attention.

    Operations match the original four-layer, six-head encoder. No decoder weights
    are exported. Positional embeddings are sliced to the currently available audio.
    """

    def __init__(self, weights: dict[str, Tensor]) -> None:
        super().__init__()
        self.weights = nn.ParameterDict(
            {
                key.removeprefix("model.encoder.").replace(".", "_"): nn.Parameter(
                    value, requires_grad=False
                )
                for key, value in weights.items()
                if key.startswith("model.encoder.")
            }
        )

    def w(self, key: str) -> Tensor:
        return cast(Tensor, self.weights[key.replace(".", "_")])

    def linear(self, x: Tensor, key: str, *, bias: bool = True) -> Tensor:
        return F.linear(x, self.w(key + ".weight"), self.w(key + ".bias") if bias else None)

    def norm(self, x: Tensor, key: str) -> Tensor:
        return F.layer_norm(x, (384,), self.w(key + ".weight"), self.w(key + ".bias"))

    def forward(self, mel: Tensor) -> Tensor:
        x = F.gelu(F.conv1d(mel, self.w("conv1.weight"), self.w("conv1.bias"), padding=1))
        x = F.gelu(F.conv1d(x, self.w("conv2.weight"), self.w("conv2.bias"), stride=2, padding=1))
        x = x.transpose(1, 2)
        x = x + self.w("embed_positions.weight")[: x.shape[1]]
        for index in range(4):
            prefix = f"layers.{index}."
            residual = x
            h = self.norm(x, prefix + "self_attn_layer_norm")
            projections = [
                self.linear(h, prefix + "self_attn." + name + "_proj", bias=name != "k")
                .reshape(1, -1, 6, 64)
                .transpose(1, 2)
                for name in ("q", "k", "v")
            ]
            q, k, v = projections
            attention = torch.softmax((q @ k.transpose(-1, -2)) / 8, dim=-1)
            h = (attention @ v).transpose(1, 2).reshape(1, -1, 384)
            x = residual + self.linear(h, prefix + "self_attn.out_proj")
            h = self.norm(x, prefix + "final_layer_norm")
            x = x + self.linear(F.gelu(self.linear(h, prefix + "fc1")), prefix + "fc2")
        return self.norm(x, "layer_norm")


def pooled(encoded: Tensor) -> Tensor:
    """Temporal mean and standard deviation retain phonetic and prosodic evidence."""
    return torch.cat((encoded.mean(1), encoded.std(1, unbiased=False)), dim=-1)


class Classifier(nn.Module):
    """One window probability, weakly supervised by the overlap scenario label."""

    mean: Tensor
    scale: Tensor

    def __init__(self, encoder: Encoder, mean: Tensor, scale: Tensor, head: nn.Linear) -> None:
        super().__init__()
        self.encoder = encoder
        self.register_buffer("mean", mean)
        self.register_buffer("scale", scale)
        self.head = head

    def forward(self, mel: Tensor) -> Tensor:
        return torch.sigmoid(self.head((pooled(self.encoder(mel)) - self.mean) / self.scale))


def examples(
    encoder: Encoder, root: Path, split: Literal["train", "dev"]
) -> tuple[Tensor, Tensor, list[dict[str, Any]]]:
    """Extract prefixes at fixed times from train/dev only, with no test-set selection."""
    assert split in ("train", "dev")
    features: list[Tensor] = []
    labels: list[float] = []
    manifest = build(root / split, split=split)
    clips = load_manifest(manifest)
    for clip in clips:
        pcm, rate = read_wav(manifest.parent / clip.clip)
        audio = resample(pcm, rate, 16000)
        # Use the same 400 ms leakage prefix as replay. Include shorter prefixes so
        # the classifier cannot rely only on the final length of a complete source.
        for seconds in (0.6, 0.8, 1.0, 1.3, 1.8, 2.4, 3.0):
            length = min(int(seconds * 16000), int(clip.speech_end * 16000))
            with torch.no_grad():
                features.append(pooled(encoder(torch.from_numpy(log_mel(audio[:length])))))
            labels.append(float(clip.label == "interruption"))
    return torch.cat(features), torch.tensor(labels)[:, None], [c.model_dump() for c in clips]


def main(output: Path = MODELS) -> None:
    """Fit only on train with a fixed threshold, then int8-export the model."""
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.use_deterministic_algorithms(True)
    checkpoint = hf_hub_download("openai/whisper-tiny", "model.safetensors", revision=REVISION)
    encoder = Encoder(load_file(checkpoint)).eval()
    with tempfile.TemporaryDirectory(prefix="bc-train-") as directory:
        root = Path(directory)
        train_x, train_y, train_records = examples(encoder, root, "train")
        dev_x, dev_y, dev_records = examples(encoder, root, "dev")
        mean, scale = train_x.mean(0), train_x.std(0).clamp(min=0.1)
        head = nn.Linear(768, 1)
        optimizer = torch.optim.AdamW(head.parameters(), lr=0.01, weight_decay=0.1)
        x = (train_x - mean) / scale
        # Class balance is computed from training labels, independent of held-out rates.
        positive_weight = (1 - train_y).sum() / train_y.sum()
        for _ in range(300):
            optimizer.zero_grad()
            loss = F.binary_cross_entropy_with_logits(head(x), train_y, pos_weight=positive_weight)
            torch.autograd.backward(loss)
            optimizer.step()
        with torch.no_grad():
            dev_probability = torch.sigmoid(head((dev_x - mean) / scale)).numpy().ravel()
        # Freeze 0.5 before test replay. Dev scores are diagnostics, not test tuning.
        model = Classifier(encoder, mean, scale, head).eval()
        raw = root / "float.onnx"
        torch.onnx.export(
            model,
            (torch.zeros(1, 80, 100),),
            str(raw),
            opset_version=17,
            input_names=["mel"],
            output_names=["probability"],
            dynamic_axes={"mel": {2: "time"}},
        )
        target = output / "classifier.onnx"
        quantize_dynamic(
            str(raw),
            str(target),
            weight_type=QuantType.QInt8,
            op_types_to_quantize=["MatMul", "Gemm"],
            per_channel=True,
        )
        provenance = {
            "model_sha256": digest(target),
            "seed": SEED,
            "threshold": 0.5,
            "encoder": "openai/whisper-tiny",
            "mel_filters_source": "https://github.com/openai/whisper/blob/v20240930/whisper/assets/mel_filters.npz",
            "mel_filters_sha256": digest(MODELS / "mel_filters.npz"),
            "encoder_revision": REVISION,
            "encoder_checkpoint_sha256": hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),
            "training": "300 AdamW full-batch steps; lr=0.01; weight_decay=0.1; balanced BCE",
            "torch_version": str(torch.__version__),
            "numpy_version": np.__version__,
            "train_sources": sorted({s for c in train_records for s in c["sources"]}),
            "dev_sources": sorted({s for c in dev_records for s in c["sources"]}),
            "train_manifest_sha256": digest(root / "train/manifest.jsonl"),
            "dev_manifest_sha256": digest(root / "dev/manifest.jsonl"),
            "dev_prefix_accuracy": float(
                np.mean((dev_probability >= 0.5) == dev_y.numpy().ravel())
            ),
            "model_bytes": target.stat().st_size,
        }
        (output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
        print(json.dumps(provenance, indent=2))


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=MODELS)
    main(parser.parse_args().output)
