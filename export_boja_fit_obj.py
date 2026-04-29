#!/usr/bin/env python3
"""Export the newest DavidBoja/SMPL-Fitting .npz result for a scan as OBJ."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scan-path", type=Path, required=True)
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--body-model-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gender", default="NEUTRAL", choices=("NEUTRAL", "MALE", "FEMALE"))
    return parser.parse_args()


def newest_fit(results_root: Path, scan_stem: str) -> Path:
    if results_root.is_file():
        return results_root

    matches = sorted(
        results_root.glob(f"*/{scan_stem}.npz"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if not matches:
        raise FileNotFoundError(
            f"No Boja fit result named {scan_stem}.npz found under {results_root}"
        )
    return matches[0]


def write_obj(path: Path, vertices: np.ndarray, faces: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("# Exported from DavidBoja/SMPL-Fitting result\n")
        for vertex in vertices:
            handle.write(f"v {vertex[0]:.9f} {vertex[1]:.9f} {vertex[2]:.9f}\n")
        for face in faces:
            a, b, c = face + 1
            handle.write(f"f {a} {b} {c}\n")


def main() -> int:
    args = parse_args()
    fit_path = newest_fit(args.results_root.resolve(), args.scan_path.stem)
    fit = np.load(fit_path)
    vertices = np.asarray(fit["vertices"]).reshape((-1, 3))

    import smplx

    model = smplx.create(
        str(args.body_model_path.resolve()),
        model_type="SMPL",
        gender=args.gender,
        num_betas=10,
        use_face_contour=False,
        ext="pkl",
    )
    faces = np.asarray(model.faces, dtype=np.int64)

    write_obj(args.output.resolve(), vertices, faces)
    print(f"Exported {args.output} from {fit_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
