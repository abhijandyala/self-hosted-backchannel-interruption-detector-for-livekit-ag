"""Acquire pinned FLEURS splits and additional eSpeak voices for the classifier experiment.

Run with the train dependency group. Source WAVs and metadata are checked in; evaluation
and training thereafter need no network. This does not turn read speech into conversational
intent labels: FLEURS sources are continuation scenarios, never natural backchannels.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import tarfile
import urllib.request
from pathlib import Path

from tools.synthesize_sources import ROOT, main as synthesize

REVISION = "b4a42ed06e12025c42f3b4eff6338ace2fe2447a"
BASE = f"https://huggingface.co/datasets/google/fleurs/resolve/{REVISION}/data"


def acquire_natural() -> None:
    """Take the first N regular archive members, independent of audio or model output."""
    records: list[dict[str, object]] = []
    existing = {
        row["sha256"]: row["path"] for row in json.loads((ROOT / "fleurs.json").read_text())
    }
    for language, config in (("en", "en_us"), ("hi", "hi_in"), ("te", "te_in")):
        for split, count in (("train", 10), ("dev", 4), ("test", 8)):
            with urllib.request.urlopen(f"{BASE}/{config}/{split}.tsv", timeout=60) as response:
                metadata = {
                    row[1]: row
                    for row in csv.reader(io.StringIO(response.read().decode()), delimiter="\t")
                }
            url = f"{BASE}/{config}/audio/{split}.tar.gz"
            with urllib.request.urlopen(url, timeout=60) as response:
                with tarfile.open(fileobj=response, mode="r|gz") as archive:
                    selected = 0
                    for member in archive:
                        name = Path(member.name).name
                        if not member.isfile() or name not in metadata:
                            continue
                        extracted = archive.extractfile(member)
                        assert extracted is not None
                        audio = extracted.read()
                        identifier = f"natural-{language}-{split}-{selected:02}"
                        checksum = hashlib.sha256(audio).hexdigest()
                        path = ROOT / existing.get(checksum, f"{identifier}.wav")
                        path.write_bytes(audio)
                        row = metadata[name]
                        records.append(
                            {
                                "id": identifier,
                                "language": language,
                                "path": path.name,
                                "transcript": row[2],
                                "label": "interruption",
                                "split": split,
                                "kind": "natural-read",
                                "source_url": url,
                                "member": member.name,
                                "license": "CC-BY-4.0",
                                "revision": REVISION,
                                "attribution": "Google FLEURS (Conneau et al., 2022)",
                                "sha256": checksum,
                            }
                        )
                        selected += 1
                        if selected == count:
                            break
                    if selected != count:
                        raise ValueError(f"not enough recordings: {config}/{split}")
            print(f"Acquired {config}/{split}: {count}", flush=True)
    (ROOT / "natural.json").write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    acquire_natural()
    synthesize(expanded=True)
