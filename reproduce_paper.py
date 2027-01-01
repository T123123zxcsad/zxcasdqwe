#!/usr/bin/env python3
"""Reproduce the manuscript's frozen-table analyses without image data or a GPU."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run(command: list[str], cwd: Path) -> None:
    print("\n$", " ".join(command), flush=True)
    subprocess.run(command, cwd=cwd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "reproduced" / "paper",
        help="Output directory for the regenerated tables and figures.",
    )
    args = parser.parse_args()
    out = args.out if args.out.is_absolute() else ROOT / args.out
    out = out.resolve()
    for name in ("results", "data", "models", "src", "reproduce_external"):
        if out == ROOT or out.is_relative_to(ROOT / name):
            parser.error("Choose a separate output directory, e.g. reproduced/paper.")
    out.mkdir(parents=True, exist_ok=True)

    run([sys.executable, "src/analysis/export_figure_tables.py", "--out", str(out / "figure_tables")], ROOT)
    run([sys.executable, "reproduce_external/reproduce.py", "--out", str(out / "automated")], ROOT)
    run(
        [
            sys.executable,
            "reproduce_external/within_setting_control.py",
            "reproduce_external/data/internal_primary_scores.csv",
            "--out",
            str(out / "s1"),
        ],
        ROOT,
    )
    run(
        [
            sys.executable,
            "reproduce_external/plot_within_setting.py",
            str(out / "s1" / "screening_by_setting.csv"),
            "--out",
            str(out / "s1" / "Figure_S1"),
        ],
        ROOT,
    )
    run(
        [
            sys.executable,
            "src/analysis/analyze_external_expert_ratings.py",
            "--root",
            ".",
            "--similarity",
            "data/explainability/external_validation/external_similarity_input.csv",
            "--out",
            str(out / "external_expert"),
        ],
        ROOT,
    )
    run(
        [
            sys.executable,
            "src/analysis/rebuild_paper_figures.py",
            "--out",
            str(out / "internal_figures"),
        ],
        ROOT,
    )

    run([sys.executable, "src/analysis/rebuild_screening.py", "--run", str(out)], ROOT)

    files = sorted(str(path.relative_to(out)) for path in out.rglob("*") if path.is_file() and path.name != "reproduction_manifest.json")
    manifest = {"output_root": ".", "files": files}
    (out / "reproduction_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(f"\nCompleted frozen-table reproduction in {out}")


if __name__ == "__main__":
    main()
