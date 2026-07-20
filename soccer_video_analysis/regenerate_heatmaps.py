from __future__ import annotations

import argparse
import csv
from pathlib import Path

if __package__ is None or __package__ == "":
    import sys

    sys.path.append(str(Path(__file__).resolve().parents[1]))

from soccer_video_analysis.field_heatmap import FieldHeatmapWriter, FieldPosition


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Regenerate field heatmap images from saved field_positions.csv")
    parser.add_argument("--positions-csv", required=True)
    parser.add_argument("--output-dir", help="Defaults to the positions CSV parent directory.")
    parser.add_argument("--canvas-width", type=int, default=1200)
    parser.add_argument("--canvas-height", type=int, default=800)
    parser.add_argument("--heat-radius", type=int, default=45)
    return parser.parse_args()


def load_positions(path: str | Path) -> list[FieldPosition]:
    positions: list[FieldPosition] = []
    with Path(path).open("r", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            positions.append(
                FieldPosition(
                    frame_index=int(row["frame_index"]),
                    timestamp_seconds=float(row["timestamp_seconds"]),
                    timestamp_hhmmss=row["timestamp_hhmmss"],
                    object_type=row["object_type"],
                    object_id=row["object_id"],
                    team_color=row["team_color"],
                    field_x=float(row["field_x"]),
                    field_y=float(row["field_y"]),
                    confidence=float(row["confidence"]),
                    note=row.get("note", ""),
                )
            )
    return positions


def main() -> int:
    args = parse_args()
    positions_csv = Path(args.positions_csv)
    output_dir = Path(args.output_dir) if args.output_dir else positions_csv.parent
    writer = FieldHeatmapWriter(
        canvas_width=args.canvas_width,
        canvas_height=args.canvas_height,
        heat_radius=args.heat_radius,
    )
    writer.add_positions(load_positions(positions_csv))
    paths = writer.write(output_dir)
    for name, path in paths.items():
        print(f"{name}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
