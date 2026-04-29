#!/usr/bin/env python3
"""
Preprocess topcode-annotated OBJ avatars through an SMPL-style repair stage.

This script is intentionally backend-driven. The default backend is
`passthrough`, which copies the OBJ while exercising folder/report/topcode
handling. The `boja` backend wraps DavidBoja/SMPL-Fitting through command
templates so the licensed model files and environment stay outside this repo.

External backend command placeholders:
    {input}   raw source OBJ path
    {output}  repaired OBJ path to create

External example:
    python smpl_repair.py --backend external \
        --external-command "python fit_smpl.py --input {input} --output {output}"

Boja example:
    python smpl_repair.py --backend boja --transfer-topcodes \
        --boja-repo C:\\tools\\SMPL-Fitting
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


BOJA_TOPCODE_LANDMARKS = {
    10: "Crotch",
    14: "Crotch",
    31: "Cervicale",
    47: "Suprasternale",
    # SMPL's anatomical right side is negative X in the neutral template,
    # while this topcode rig treats avatar right as positive X. Swap labels
    # here so Boja's landmark constraints land on the visible avatar side.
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
    121: "Lt. Thelion/Bustpoint",
    143: "Rt. Thelion/Bustpoint",
    151: "Lt. 10th Rib",
    155: "Rt. 10th Rib",
    157: "Lt. Iliocristale",
    167: "Rt. Iliocristale",
    185: "Lt. Femoral Lateral Epicn",
    199: "Rt. Femoral Lateral Epicn",
    203: "Lt. Lateral Malleolus",
    205: "Rt. Lateral Malleolus",
    211: "Lt. Metatarsal Phal. I",
    213: "Rt. Metatarsal Phal. I",
}


@dataclass(frozen=True)
class TopcodePoint:
    topcode: int
    xyz: tuple[float, float, float]


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=script_dir / "input")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=script_dir / "output" / "smpl_repaired",
    )
    parser.add_argument(
        "--report-path",
        type=Path,
        default=script_dir / "output" / "smpl_repaired" / "smpl_repair_report.csv",
    )
    parser.add_argument(
        "--backend",
        choices=("passthrough", "external", "boja"),
        default="passthrough",
    )
    parser.add_argument(
        "--external-command",
        default="",
        help="Command template for external SMPL fitting. Use {input} and {output}.",
    )
    parser.add_argument(
        "--transfer-topcodes",
        action="store_true",
        help="Project source topcode comments onto the repaired OBJ by nearest vertex.",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=script_dir / "output" / "smpl_work",
        help="Scratch folder for backend-specific temporary files.",
    )
    parser.add_argument(
        "--fit-cache-dir",
        type=Path,
        default=script_dir / "output" / "smpl_fit_cache",
        help="Folder for reusable fitted SMPL .npz files.",
    )
    parser.add_argument(
        "--force-refit",
        action="store_true",
        help="Ignore cached .npz fits and run the selected fitter again.",
    )
    parser.add_argument(
        "--boja-repo",
        type=Path,
        default=script_dir / "third_party" / "SMPL-Fitting",
        help="Path to a local DavidBoja/SMPL-Fitting checkout.",
    )
    parser.add_argument(
        "--boja-fit-command",
        default="",
        help=(
            "Optional command template run inside --boja-repo for fitting. "
            "If omitted, this script calls Boja fit_body_model.py safely "
            "without shell quoting."
        ),
    )
    parser.add_argument(
        "--boja-export-command",
        default="",
        help=(
            "Command template run inside --boja-repo to write {output}. "
            "If omitted, this script exports the newest Boja .npz fit to OBJ. "
            "Placeholders: {python}, {input}, {landmarks}, {fit_dir}, "
            "{boja_repo}, {output}."
        ),
    )
    return parser.parse_args()


def parse_topcode_points(obj_path: Path) -> list[TopcodePoint]:
    points: list[TopcodePoint] = []
    pending_topcode: int | None = None

    with obj_path.open("r", encoding="utf-8", errors="replace") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if line.startswith("# topcode_marker"):
                parts = line.split()
                pending_topcode = int(parts[2]) if len(parts) == 3 and parts[2].isdigit() else None
                continue

            if not line.startswith("v "):
                continue

            parts = line.split()
            if pending_topcode is not None and len(parts) >= 4:
                points.append(
                    TopcodePoint(
                        pending_topcode,
                        (float(parts[1]), float(parts[2]), float(parts[3])),
                    )
                )
            pending_topcode = None

    return points


def parse_vertices(obj_path: Path) -> list[tuple[float, float, float]]:
    vertices: list[tuple[float, float, float]] = []
    with obj_path.open("r", encoding="utf-8", errors="replace") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line.startswith("v "):
                continue
            parts = line.split()
            if len(parts) >= 4:
                vertices.append((float(parts[1]), float(parts[2]), float(parts[3])))
    return vertices


def dist2(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    dx = a[0] - b[0]
    dy = a[1] - b[1]
    dz = a[2] - b[2]
    return dx * dx + dy * dy + dz * dz


def nearest_vertex_indices(
    topcodes: list[TopcodePoint],
    vertices: list[tuple[float, float, float]],
) -> dict[int, list[int]]:
    markers_by_vertex: dict[int, list[int]] = {}
    if not vertices:
        return markers_by_vertex

    for point in topcodes:
        nearest_index = min(range(len(vertices)), key=lambda index: dist2(point.xyz, vertices[index]))
        markers_by_vertex.setdefault(nearest_index, []).append(point.topcode)
    return markers_by_vertex


def strip_topcode_comments(lines: list[str]) -> list[str]:
    return [line for line in lines if not line.lstrip().startswith("# topcode_marker")]


def inject_topcodes(
    repaired_obj_path: Path,
    source_topcodes: list[TopcodePoint],
) -> None:
    vertices = parse_vertices(repaired_obj_path)
    markers_by_vertex = nearest_vertex_indices(source_topcodes, vertices)

    lines = repaired_obj_path.read_text(encoding="utf-8", errors="replace").splitlines()
    lines = strip_topcode_comments(lines)

    output_lines: list[str] = []
    vertex_index = 0
    for line in lines:
        if line.startswith("v "):
            for topcode in markers_by_vertex.get(vertex_index, []):
                output_lines.append(f"# topcode_marker {topcode}")
            vertex_index += 1
        output_lines.append(line)

    repaired_obj_path.write_text("\n".join(output_lines) + "\n", encoding="utf-8")


def write_boja_landmarks(
    landmark_path: Path,
    topcodes: list[TopcodePoint],
) -> None:
    landmark_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, list[float]] = {}
    crotch_points: list[TopcodePoint] = []

    for point in topcodes:
        name = BOJA_TOPCODE_LANDMARKS.get(point.topcode)
        if name is None:
            continue
        if point.topcode in (10, 14):
            crotch_points.append(point)
            continue
        payload[name] = [point.xyz[0], point.xyz[1], point.xyz[2]]

    if crotch_points:
        x = sum(point.xyz[0] for point in crotch_points) / len(crotch_points)
        y = sum(point.xyz[1] for point in crotch_points) / len(crotch_points)
        z = sum(point.xyz[2] for point in crotch_points) / len(crotch_points)
        payload["Crotch"] = [x, y, z]

    if not payload:
        raise ValueError("No topcodes could be mapped to Boja SMPL landmark names.")

    landmark_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def run_passthrough(input_path: Path, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(input_path, output_path)


def run_external(input_path: Path, output_path: Path, command_template: str) -> None:
    if not command_template:
        raise ValueError("--external-command is required when --backend external")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    command = command_template.format(input=str(input_path), output=str(output_path))
    subprocess.run(command, shell=True, check=True)
    if not output_path.exists():
        raise RuntimeError(f"External backend did not create output OBJ: {output_path}")


def format_backend_command(
    command_template: str,
    *,
    input_path: Path,
    landmark_path: Path,
    fit_dir: Path,
    output_path: Path,
    boja_repo: Path,
) -> str:
    return command_template.format(
        input=str(input_path),
        landmarks=str(landmark_path),
        fit_dir=str(fit_dir),
        output=str(output_path),
        boja_repo=str(boja_repo),
        python=sys.executable,
    )


def run_shell_command(command: str, cwd: Path) -> None:
    subprocess.run(command, cwd=str(cwd), shell=True, check=True)


def run_command(args: list[str], cwd: Path) -> None:
    subprocess.run(args, cwd=str(cwd), check=True)


def find_newest_boja_fit(results_root: Path, stem: str) -> Path:
    matches = sorted(
        results_root.glob(f"*/{stem}.npz"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if not matches:
        raise FileNotFoundError(f"No Boja fit result found for {stem} under {results_root}")
    return matches[0]


def run_boja(
    input_path: Path,
    output_path: Path,
    source_topcodes: list[TopcodePoint],
    work_dir: Path,
    fit_cache_dir: Path,
    force_refit: bool,
    boja_repo: Path,
    fit_command_template: str,
    export_command_template: str,
) -> str:
    if not boja_repo.exists():
        raise FileNotFoundError(
            f"Boja SMPL-Fitting repo not found: {boja_repo}. "
            "Clone it there or pass --boja-repo."
        )

    stem = input_path.stem
    fit_dir = work_dir / "boja" / stem
    cached_fit_path = fit_cache_dir / f"{stem}.npz"
    landmark_path = fit_dir / f"{stem}_topcode_landmarks.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fit_cache_dir.mkdir(parents=True, exist_ok=True)
    fit_dir.mkdir(parents=True, exist_ok=True)
    write_boja_landmarks(landmark_path, source_topcodes)

    cache_status = "miss"
    if cached_fit_path.exists() and not force_refit:
        cache_status = "hit"
    elif fit_command_template:
        fit_command = format_backend_command(
            fit_command_template,
            input_path=input_path,
            landmark_path=landmark_path,
            fit_dir=fit_dir,
            output_path=output_path,
            boja_repo=boja_repo,
        )
        run_shell_command(fit_command, boja_repo)
    else:
        run_command(
            [
                sys.executable,
                "fit_body_model.py",
                "onto_scan",
                "--scan_path",
                str(input_path),
                "--landmark_path",
                str(landmark_path),
            ],
            boja_repo,
        )

        newest_fit_path = find_newest_boja_fit(boja_repo / "results", stem)
        shutil.copyfile(newest_fit_path, cached_fit_path)
        cache_status = "stored"

    if export_command_template:
        export_command = format_backend_command(
            export_command_template,
            input_path=input_path,
            landmark_path=landmark_path,
            fit_dir=fit_dir,
            output_path=output_path,
            boja_repo=boja_repo,
        )
        run_shell_command(export_command, boja_repo)
    else:
        export_script = Path(__file__).resolve().parent / "scripts" / "export_boja_fit_obj.py"
        run_command(
            [
                sys.executable,
                str(export_script),
                "--scan-path",
                str(input_path),
                "--results-root",
                str(cached_fit_path),
                "--body-model-path",
                str(boja_repo / "data" / "body_models" / "smpl" / "SMPL_NEUTRAL.pkl"),
                "--output",
                str(output_path),
            ],
            boja_repo,
        )
    if not output_path.exists():
        raise RuntimeError(f"Boja backend did not create output OBJ: {output_path}")
    return cache_status


def process_avatar(
    input_path: Path,
    output_dir: Path,
    backend: str,
    external_command: str,
    transfer_topcodes: bool,
    work_dir: Path,
    fit_cache_dir: Path,
    force_refit: bool,
    boja_repo: Path,
    boja_fit_command: str,
    boja_export_command: str,
) -> dict[str, str]:
    output_path = output_dir / input_path.name
    source_topcodes = parse_topcode_points(input_path)
    warnings = ""

    if backend == "passthrough":
        run_passthrough(input_path, output_path)
    elif backend == "external":
        run_external(input_path, output_path, external_command)
    elif backend == "boja":
        cache_status = run_boja(
            input_path,
            output_path,
            source_topcodes,
            work_dir,
            fit_cache_dir,
            force_refit,
            boja_repo,
            boja_fit_command,
            boja_export_command,
        )
        warnings = f"fit_cache={cache_status}"
    else:
        raise ValueError(f"Unsupported backend: {backend}")

    if transfer_topcodes:
        inject_topcodes(output_path, source_topcodes)

    return {
        "avatar": input_path.name,
        "status": "ok",
        "backend": backend,
        "source_topcodes": str(len(source_topcodes)),
        "output_path": str(output_path),
        "warnings": warnings,
    }


def error_row(input_path: Path, backend: str, message: str) -> dict[str, str]:
    return {
        "avatar": input_path.name,
        "status": "error",
        "backend": backend,
        "source_topcodes": "",
        "output_path": "",
        "warnings": message,
    }


def write_report(report_path: Path, rows: list[dict[str, str]]) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "avatar",
                "status",
                "backend",
                "source_topcodes",
                "output_path",
                "warnings",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    args = parse_args()
    input_dir = args.input_dir.resolve()
    output_dir = args.output_dir.resolve()
    report_path = args.report_path.resolve()
    work_dir = args.work_dir.resolve()
    fit_cache_dir = args.fit_cache_dir.resolve()
    boja_repo = args.boja_repo.resolve()

    if not input_dir.exists():
        print(f"Input directory does not exist: {input_dir}")
        return 1

    obj_paths = sorted(input_dir.glob("*.obj"))
    if not obj_paths:
        print(f"No OBJ files found in {input_dir}")
        return 1

    rows: list[dict[str, str]] = []
    for obj_path in obj_paths:
        print(f"[smpl] Processing {obj_path.name}")
        try:
            row = process_avatar(
                obj_path,
                output_dir,
                args.backend,
                args.external_command,
                args.transfer_topcodes,
                work_dir,
                fit_cache_dir,
                args.force_refit,
                boja_repo,
                args.boja_fit_command,
                args.boja_export_command,
            )
            print(f"[smpl] Saved {row['output_path']}")
        except Exception as exc:  # noqa: BLE001
            row = error_row(obj_path, args.backend, str(exc))
            print(f"[smpl] Failed {obj_path.name}: {exc}")
        rows.append(row)

    write_report(report_path, rows)
    failures = [row for row in rows if row["status"] != "ok"]
    print(f"[smpl] Wrote report: {report_path}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
