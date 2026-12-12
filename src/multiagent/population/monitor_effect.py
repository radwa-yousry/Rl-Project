"""Merge monitor-on and monitor-off population summaries."""
from __future__ import annotations

import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
ON_PATH = ROOT / "results" / "m5" / "population_summary.csv"
OFF_PATH = ROOT / "results" / "m5" / "without_monitor" / "population_summary.csv"
DOC_PATH = ROOT / "docs" / "m5" / "monitor_effect.md"


def _read(path: Path):
    with path.open("r", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def main() -> None:
    on_rows = {(
        row["model"],
        row["trained_profile"],
        row["test_profile"],
    ): row for row in _read(ON_PATH)}
    off_rows = {(
        row["model"],
        row["trained_profile"],
        row["test_profile"],
    ): row for row in _read(OFF_PATH)}

    keys = sorted(on_rows)
    lines = [
        "# Progress Monitor Effect",
        "",
        "Monitor-on and monitor-off results are merged on `model`, `trained_profile`, and `test_profile`. Source files:",
        "",
        "- `results/m5/population_summary.csv`",
        "- `results/m5/without_monitor/population_summary.csv`",
        "",
        "| Policy | Test profile | Forced revisions/episode | Learning gain on | Learning gain off |",
        "|---|---|---:|---:|---:|",
    ]
    for key in keys:
        if key not in off_rows:
            continue
        model, trained_profile, test_profile = key
        on = on_rows[key]
        off = off_rows[key]
        policy = f"{model}:{trained_profile}"
        lines.append(
            f"| {policy} | {test_profile} | "
            f"{float(on['forced_revisions_mean']):.2f} | "
            f"{float(on['learning_gain_mean']):.3f} | "
            f"{float(off['learning_gain_mean']):.3f} |"
        )

    lines.extend([
        "",
        "## Interpretation",
        "",
        "The monitor acts as a safety net. It intervenes most for weak, non-adaptive policies such as fixed path and rarely for trained RL policies, which already revisit weak topics. The reported gains are small and the differences in this table are not presented as statistically significant unless a confidence interval supports a clear separation.",
    ])
    DOC_PATH.parent.mkdir(parents=True, exist_ok=True)
    DOC_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(DOC_PATH)


if __name__ == "__main__":
    main()
