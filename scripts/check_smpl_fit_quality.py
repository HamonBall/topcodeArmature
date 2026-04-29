#!/usr/bin/env python3
"""Check cached SMPL fits against source topcode landmark positions."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


SMPL_INDEX_LANDMARKS = {
    "Crotch": 1353,
    "Lt. Acromion": 1862,
    "Rt. Acromion": 5342,
    "Lt. Axilla, Ant.": 1871,
    "Lt. Axilla, Post.": 2991,
    "Rt. Axilla, Ant.": 5332,
    "Rt. Axilla, Post.": 6450,
    "Lt. Olecranon": 1736,
    "Rt. Olecranon": 5205,
    "Lt. Ulnar Styloid": 2108,
    "Rt. Ulnar Styloid": 5520,
    "Lt. Femoral Lateral Epicn": 1008,
    "Rt. Femoral Lateral Epicn": 4493,
    "Lt. Lateral Malleolus": 3327,
    "Rt. Lateral Malleolus": 6728,
}


TOPCODE_TO_SMPL = {
    10: "Crotch",
    14: "Crotch",
    61: "Lt. Acromion",
    79: "Rt. Acromion",
    87: "Lt. Axilla, Ant.",
    91: "Lt. Axilla, Post.",
    93: "Rt. Axilla, Ant.",
    103: "Rt. Axilla, Post.",
    107: "Lt. Olecranon",
    109: "Rt. Olecranon",
    115: "Lt. Ulnar Styloid",
    117: "Rt. Ulnar Styloid",
    185: "Lt. Femoral Lateral Epicn",
    199: "Rt. Femoral Lateral Epicn",
    203: "Lt. Lateral Malleolus",
    205: "Rt. Lateral Malleolus",
}


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=root / "input")
    parser.add_argument("--fit-cache-dir", type=Path, default=root / "output" / "smpl_fit_cache")
    parser.add_argument(
        "--report-path",
        type=Path,
        default=root / "output" / "smpl_fit_cache" / "fit_quality_report.csv",
    )
    parser.add_argument("--warn-threshold", type=float, default=0.12)
    parser.add_argument("--fail-threshold", type=float, default=0.25)
    return parser.parse_args()


def parse_topcodes(obj_path: Path) -> dict[int, np.ndarray]:
    topcodes: dict[int, np.ndarray] = {}
    pending: int | None = None
    with obj_path.open("r", encoding="utf-8", errors="replace") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if line.startswith("# topcode_marker"):
                parts = line.split()
                pending = int(parts[2]) if len(parts) >= 3 else None
                continue
            if line.startswith("v "):
                parts = line.split()
                if pending is not None:
                    topcodes[pending] = np.array(
                        [float(parts[1]), float(parts[2]), float(parts[3])],
                        dtype=np.float32,
                    )
                pending = None
    return topcodes


def landmark_errors(obj_path: Path, fit_path: Path) -> dict[str, float | str]:
    topcodes = parse_topcodes(obj_path)
    vertices = np.load(fit_path)["vertices"].reshape((-1, 3))
    errors: list[float] = []
    worst_name = ""
    worst_error = 0.0

    crotch_points = [topcodes[code] for code in (10, 14) if code in topcodes]
    if crotch_points:
        topcodes[10] = np.mean(crotch_points, axis=0)
        topcodes[14] = topcodes[10]

    for code, smpl_name in TOPCODE_TO_SMPL.items():
        if code not in topcodes:
            continue
        smpl_index = SMPL_INDEX_LANDMARKS[smpl_name]
        error = float(np.linalg.norm(vertices[smpl_index] - topcodes[code]))
        errors.append(error)
        if error > worst_error:
            worst_error = error
            worst_name = f"{code}:{smpl_name}"

    mean_error = sum(errors) / len(errors) if errors else 999.0
    return {
        "mean_error_m": f"{mean_error:.4f}",
        "max_error_m": f"{worst_error:.4f}",
        "worst_landmark": worst_name,
        "landmarks_checked": str(len(errors)),
    }


def main() -> int:
    args = parse_args()
    rows = []
    for fit_path in sorted(args.fit_cache_dir.glob("*.npz")):
        obj_path = args.input_dir / f"{fit_path.stem}.obj"
        if not obj_path.exists():
            continue
        row = {"avatar": obj_path.name, "fit": str(fit_path)}
        row.update(landmark_errors(obj_path, fit_path))
        max_error = float(row["max_error_m"])
        if max_error > args.fail_threshold:
            row["status"] = "fail"
        elif max_error > args.warn_threshold:
            row["status"] = "warn"
        else:
            row["status"] = "ok"
        rows.append(row)

    args.report_path.parent.mkdir(parents=True, exist_ok=True)
    with args.report_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "avatar",
                "status",
                "mean_error_m",
                "max_error_m",
                "worst_landmark",
                "landmarks_checked",
                "fit",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {args.report_path}")
    return 1 if any(row["status"] == "fail" for row in rows) else 0


if __name__ == "__main__":
    raise SystemExit(main())
