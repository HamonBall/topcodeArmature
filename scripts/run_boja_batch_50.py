#!/usr/bin/env python3
"""Run the five-avatar Boja 50-iteration batch with stable Windows logging."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path


def run(args: list[str], cwd: Path, log_handle) -> None:
    log_handle.write("\n> " + " ".join(args) + "\n")
    log_handle.flush()
    process = subprocess.Popen(
        args,
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    assert process.stdout is not None
    for line in process.stdout:
        print(line, end="")
        log_handle.write(line)
        log_handle.flush()
    return_code = process.wait()
    if return_code:
        raise subprocess.CalledProcessError(return_code, args)


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    python = root / ".venv-boja" / "Scripts" / "python.exe"
    boja_repo = root / "third_party" / "SMPL-Fitting"
    input_dir = root / "output" / "boja_batch_50_input"
    output_dir = root / "output" / "boja_batch_50_output"
    work_dir = root / "output" / "boja_batch_50_work"
    tmp_dir = root / ".tmp"
    log_path = output_dir / "boja_batch_50.log"

    output_dir.mkdir(parents=True, exist_ok=True)
    input_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    for name in ("1157.obj", "1039A.obj", "1158.obj", "1023.obj", "1007A.obj"):
        src = root / "input" / name
        if not src.exists():
            raise FileNotFoundError(f"Batch source avatar not found: {src}")
        shutil.copyfile(src, input_dir / name)

    os.environ["TEMP"] = str(tmp_dir)
    os.environ["TMP"] = str(tmp_dir)
    os.environ["TORCH_EXTENSIONS_DIR"] = str(tmp_dir / "torch_extensions")

    with log_path.open("w", encoding="utf-8", errors="replace") as log:
        run(
            [
                str(python),
                str(root / "scripts" / "configure_boja_for_armature.py"),
                "--boja-repo",
                str(boja_repo),
                "--iterations",
                "50",
            ],
            root,
            log,
        )
        run(
            [
                str(python),
                str(root / "smpl_repair.py"),
                "--input-dir",
                str(input_dir),
                "--output-dir",
                str(output_dir),
                "--report-path",
                str(output_dir / "smpl_repair_report.csv"),
                "--work-dir",
                str(work_dir),
                "--backend",
                "boja",
                "--transfer-topcodes",
                "--boja-repo",
                str(boja_repo),
            ],
            root,
            log,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
