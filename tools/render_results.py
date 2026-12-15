"""Render the recorded benchmark into both READMEs without hand-copying numbers."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def delay(value: float | None) -> str:
    """Format an optional measured delay without inventing a zero."""
    return "n/a" if value is None else str(round(value))


def main() -> None:
    """Replace only the benchmark block; results.json remains the source of truth."""
    report = json.loads((ROOT / "eval/results.json").read_text())
    lines = [
        "Held-out scenario results. False rates use 4 synthetic acknowledgments per language;",
        "miss rates use 11 interruptions (8 natural read recordings, 3 synthetic commands).",
        "The phrase filter receives oracle transcripts. This is not conversational accuracy.",
        "",
        "| Detector | Language | False interruptions | Missed interruptions | Median / p95 delay (ms) |",
        "| --- | --- | --- | --- | --- |",
    ]
    for row in report["metrics"]:
        if row["detector"] == "vad-words":
            continue

        lines.append(
            f"| {row['detector']} | {row['language']} | "
            f"{row['false_interruptions']}/{row['backchannels']} ({row['false_interruption_rate']:.1%}) | "
            f"{row['missed_interruptions']}/{row['interruptions']} ({row['missed_interruption_rate']:.1%}) | "
            f"{delay(row['median_delay_ms'])} / {delay(row['p95_delay_ms'])} |"
        )
    timing = report["scoring_latency"]
    lines += [
        "",
        f"CPU scoring p95: {timing['p95_wall_ms']:.2f} ms wall time, "
        f"{timing['p95_thread_cpu_ms']:.2f} ms thread CPU time "
        f"across {timing['calls']} windows (features plus ONNX, up to 3 seconds of history).",
        f"Measured on {report['machine']['platform']}, Python {report['machine']['python']}.",
        "Timing is machine-dependent. See `eval/results.json` for full rates and predictions.",
    ]
    if "full_window_latency" in report:
        full = report["full_window_latency"]
        lines += [
            "",
            f"Full three-second input benchmark: p95 {full['p95_wall_ms']:.2f} ms wall / "
            f"{full['p95_thread_cpu_ms']:.2f} ms thread CPU, 100 calls after 10 warmups.",
        ]
    content = "\n".join(lines)
    for filename in ("README.md", "eval/README.md"):
        path = ROOT / filename
        text = path.read_text()
        prefix, rest = text.split("<!-- benchmark:start -->")
        _, suffix = rest.split("<!-- benchmark:end -->")
        path.write_text(
            prefix
            + "<!-- benchmark:start -->\n\n"
            + content
            + "\n\n<!-- benchmark:end -->"
            + suffix
        )


if __name__ == "__main__":
    main()
