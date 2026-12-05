import argparse
import csv
import json
import random
import sys
from pathlib import Path

from pipeline import reading_metrics
from translate_sub import parse_srt


def main():
    parser = argparse.ArgumentParser(
        description="Compare aligned subtitle variants for one episode."
    )
    parser.add_argument("source", type=Path)
    parser.add_argument("variants", type=Path, nargs="+")
    parser.add_argument("--sample", type=int, default=20)
    args = parser.parse_args()

    if args.sample < 1:
        parser.error("Sample size must be positive.")

    source = parse_srt(args.source.read_text(encoding="utf-8-sig"))
    variants = []

    for path in args.variants:
        rows = parse_srt(path.read_text(encoding="utf-8-sig"))
        if [row[:2] for row in rows] != [row[:2] for row in source]:
            parser.error(f"Cue alignment differs: {path}")

        variants.append(rows)

        flagged = 0
        for _, timing, text in rows:
            metrics = reading_metrics(timing, text)
            widths = metrics["line_lengths"]

            if (metrics["duration_seconds"] <= 0 or (metrics["characters_per_second"] or 0) > 17 or max(widths) > 42 or len(widths) > 2):
                flagged += 1
        print(
            json.dumps({
                "variant": str(path),
                "cues": len(rows),
                "readability_flags": flagged}),
            file=sys.stderr
        )
    writer = csv.writer(sys.stdout)
    writer.writerow([
        "cue",
        "timing",
        "source",
        *map(str, args.variants),
        "human_notes"
    ])
    for idx in sorted(random.Random(42).sample(range(len(source)), min(args.sample, len(source)))):
        writer.writerow([
            *source[idx],
            *(rows[idx][2] for rows in variants),
            ""
        ])


if __name__ == "__main__":
    main()
