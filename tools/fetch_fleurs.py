"""Optionally re-fetch the three pinned, unmodified Google FLEURS source recordings.

Run: uv run python tools/fetch_fleurs.py
Uses only stdlib networking. Offline builds and evaluation never call this script.
"""

from __future__ import annotations

import hashlib
import json
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "backchannel_eval/data/sources"


def main() -> None:
    """Stream each archive until the exact pinned member; verify before writing."""
    records = json.loads((ROOT / "fleurs.json").read_text())
    for record in records:
        with urllib.request.urlopen(record["source_url"], timeout=60) as response:
            with tarfile.open(fileobj=response, mode="r|gz") as archive:
                for member in archive:
                    if member.name != record["member"] or not member.isfile():
                        continue
                    extracted = archive.extractfile(member)
                    assert extracted is not None
                    audio = extracted.read()
                    if hashlib.sha256(audio).hexdigest() != record["sha256"]:
                        raise ValueError(f"source checksum mismatch: {record['id']}")
                    (ROOT / record["path"]).write_bytes(audio)
                    break
                else:
                    raise ValueError(f"missing source: {record['id']}")


if __name__ == "__main__":
    main()
