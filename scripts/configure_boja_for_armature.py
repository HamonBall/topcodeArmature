#!/usr/bin/env python3
"""Patch DavidBoja/SMPL-Fitting config for this local armature project."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import yaml


BOJA_LANDMARKS = [
    "Crotch",
    "Cervicale",
    "Suprasternale",
    "Rt. Acromion",
    "Lt. Acromion",
    "Rt. Axilla, Ant.",
    "Rt. Axilla, Post.",
    "Lt. Axilla, Ant.",
    "Lt. Axilla, Post.",
    "Rt. Olecranon",
    "Lt. Olecranon",
    "Rt. Ulnar Styloid",
    "Lt. Ulnar Styloid",
    "Rt. Thelion/Bustpoint",
    "Lt. Thelion/Bustpoint",
    "Rt. 10th Rib",
    "Lt. 10th Rib",
    "Rt. Iliocristale",
    "Lt. Iliocristale",
    "Rt. Femoral Lateral Epicn",
    "Lt. Femoral Lateral Epicn",
    "Rt. Lateral Malleolus",
    "Lt. Lateral Malleolus",
    "Rt. Metatarsal Phal. I",
    "Lt. Metatarsal Phal. I",
]


def as_posix(path: Path) -> str:
    return path.resolve().as_posix()


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--boja-repo",
        type=Path,
        default=root / "third_party" / "SMPL-Fitting",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=500,
        help="Body-model fitting iterations to write into Boja config.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    boja_repo = args.boja_repo.resolve()
    config_path = boja_repo / "configs" / "config.yaml"
    backup_path = boja_repo / "configs" / "config.original.yaml"

    if not config_path.exists():
        raise FileNotFoundError(f"Boja config not found: {config_path}")

    if not backup_path.exists():
        shutil.copyfile(config_path, backup_path)

    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    config["fit_body_model_optimization"]["iterations"] = args.iterations
    config["fit_body_model_optimization"]["start_lr_decay_iteration"] = max(
        1, int(args.iterations * 0.9)
    )
    config["fit_body_model_optimization"]["use_landmarks"] = BOJA_LANDMARKS
    config["fit_vertices_optimization"]["use_landmarks"] = BOJA_LANDMARKS

    config["general"]["pause_script_after_fitting"] = False
    config["web_visualization"]["visualize"] = False

    config["paths"]["body_models_path"] = as_posix(boja_repo / "data" / "body_models")
    config["paths"]["prior_path"] = as_posix(boja_repo / "data" / "prior")
    config["paths"]["save_path"] = as_posix(boja_repo / "results")

    with config_path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)

    print(f"Patched Boja config: {config_path}")
    print(f"Original preserved at: {backup_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
