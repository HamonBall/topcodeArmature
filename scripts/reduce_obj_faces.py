#!/usr/bin/env python3
"""
Reduce OBJ face counts while preserving topcode marker comments.

Run with Blender:

    blender --background --python scripts/reduce_obj_faces.py -- \
        --input-dir input \
        --output-dir output/reduced_20k_smooth \
        --target-faces 20000

The reducer exports each OBJ through Blender's Decimate modifier, then reinserts
`# topcode_marker <id>` comments before the nearest surviving output vertex.
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import bpy
from mathutils import Vector


TOPCODE_RE = re.compile(r"^#\s*topcode_marker\s+(\d+)\s*$")


@dataclass(frozen=True)
class TopcodeMarker:
    topcode: int
    co: Vector


def blender_args() -> list[str]:
    if "--" not in sys.argv:
        return []
    return sys.argv[sys.argv.index("--") + 1 :]


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    project_dir = script_dir.parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=project_dir / "input")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_dir / "output" / "reduced_20k_smooth",
    )
    parser.add_argument(
        "--report-path",
        type=Path,
        default=project_dir / "output" / "reduced_20k_smooth" / "reduction_report.csv",
    )
    parser.add_argument("--target-faces", type=int, default=20000)
    parser.add_argument(
        "--min-ratio",
        type=float,
        default=0.02,
        help="Clamp decimation ratio so accidental tiny targets do not erase the mesh.",
    )
    return parser.parse_args(blender_args())


def parse_obj_markers(obj_path: Path) -> list[TopcodeMarker]:
    markers: list[TopcodeMarker] = []
    pending_topcode: int | None = None

    with obj_path.open("r", encoding="utf-8", errors="replace") as handle:
        for raw_line in handle:
            line = raw_line.rstrip("\r\n")
            match = TOPCODE_RE.match(line)
            if match:
                pending_topcode = int(match.group(1))
                continue

            if not line.startswith("v "):
                continue

            parts = line.split()
            if len(parts) < 4:
                pending_topcode = None
                continue
            if pending_topcode is not None:
                markers.append(
                    TopcodeMarker(
                        pending_topcode,
                        Vector((float(parts[1]), float(parts[2]), float(parts[3]))),
                    )
                )
            pending_topcode = None

    return markers


def count_obj_faces(obj_path: Path) -> int:
    count = 0
    with obj_path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.startswith("f "):
                count += 1
    return count


def find_material_path(obj_path: Path) -> Path | None:
    with obj_path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.startswith("mtllib "):
                candidate = obj_path.parent / line.split(maxsplit=1)[1].strip()
                if candidate.exists():
                    return candidate

    stem_candidate = obj_path.with_suffix(".mtl")
    if stem_candidate.exists():
        return stem_candidate

    materials = sorted(obj_path.parent.glob("*.mtl"))
    return materials[0] if materials else None


def material_name(mtl_path: Path) -> str:
    with mtl_path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.startswith("newmtl "):
                return line.split(maxsplit=1)[1].strip()
    return mtl_path.stem


def apply_material_reference(obj_path: Path, mtl_path: Path | None) -> str:
    if mtl_path is None:
        return ""

    target_mtl = obj_path.parent / mtl_path.name
    if mtl_path.resolve() != target_mtl.resolve():
        sanitized_lines = []
        for line in mtl_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.lower().startswith("map_"):
                continue
            sanitized_lines.append(line)
        target_mtl.write_text("\n".join(sanitized_lines) + "\n", encoding="utf-8")

    usemtl_name = material_name(target_mtl)
    lines = obj_path.read_text(encoding="utf-8", errors="replace").splitlines()
    filtered = [
        line
        for line in lines
        if not line.startswith("mtllib ") and not line.startswith("usemtl ")
    ]

    rewritten: list[str] = [f"mtllib {target_mtl.name}"]
    inserted_usemtl = False
    for line in filtered:
        if not inserted_usemtl and line.startswith("f "):
            rewritten.append(f"usemtl {usemtl_name}")
            inserted_usemtl = True
        rewritten.append(line)

    obj_path.write_text("\n".join(rewritten) + "\n", encoding="utf-8")
    return target_mtl.name


def clear_scene() -> None:
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    for block_list in (bpy.data.meshes, bpy.data.materials, bpy.data.images):
        for block in list(block_list):
            if block.users == 0:
                block_list.remove(block)


def import_obj(obj_path: Path) -> bpy.types.Object:
    if hasattr(bpy.ops.wm, "obj_import"):
        bpy.ops.wm.obj_import(
            filepath=str(obj_path),
            forward_axis="NEGATIVE_Y",
            up_axis="Z",
        )
    else:
        bpy.ops.import_scene.obj(
            filepath=str(obj_path),
            axis_forward="-Y",
            axis_up="Z",
        )

    mesh_objects = [obj for obj in bpy.context.selected_objects if obj.type == "MESH"]
    if not mesh_objects:
        raise RuntimeError(f"No mesh imported from {obj_path}")
    mesh_object = max(mesh_objects, key=lambda obj: len(obj.data.vertices))
    bpy.context.view_layer.objects.active = mesh_object
    return mesh_object


def mesh_face_count(mesh_object: bpy.types.Object) -> int:
    bpy.context.view_layer.update()
    return len(mesh_object.data.polygons)


def decimate_mesh(mesh_object: bpy.types.Object, ratio: float) -> None:
    bpy.ops.object.select_all(action="DESELECT")
    mesh_object.select_set(True)
    bpy.context.view_layer.objects.active = mesh_object

    remaining_ratio = ratio
    pass_index = 1
    while remaining_ratio < 0.999:
        pass_ratio = max(remaining_ratio, 0.55)
        modifier = mesh_object.modifiers.new(name=f"Reduce_Faces_{pass_index}", type="DECIMATE")
        modifier.ratio = pass_ratio
        if hasattr(modifier, "use_collapse_triangulate"):
            modifier.use_collapse_triangulate = False
        bpy.ops.object.modifier_apply(modifier=modifier.name)

        remaining_ratio /= pass_ratio
        pass_index += 1
        if pass_index > 12:
            break


def trim_to_target_faces(mesh_object: bpy.types.Object, target_faces: int) -> None:
    current_faces = mesh_face_count(mesh_object)
    if current_faces <= target_faces:
        return

    ratio = max(0.90, target_faces / current_faces)
    modifier = mesh_object.modifiers.new(name="Reduce_Faces_Final", type="DECIMATE")
    modifier.ratio = ratio
    if hasattr(modifier, "use_collapse_triangulate"):
        modifier.use_collapse_triangulate = False
    bpy.ops.object.modifier_apply(modifier=modifier.name)


def smooth_mesh_shading(mesh_object: bpy.types.Object) -> None:
    bpy.ops.object.select_all(action="DESELECT")
    mesh_object.select_set(True)
    bpy.context.view_layer.objects.active = mesh_object

    mesh = mesh_object.data
    mesh.validate(clean_customdata=False)
    for polygon in mesh.polygons:
        polygon.use_smooth = True
    mesh.update()

    try:
        modifier = mesh_object.modifiers.new(name="Weighted_Normals", type="WEIGHTED_NORMAL")
        modifier.keep_sharp = True
        bpy.context.view_layer.objects.active = mesh_object
        bpy.ops.object.modifier_apply(modifier=modifier.name)
    except Exception:  # noqa: BLE001
        # Smooth polygon shading is the important part. Weighted normals are
        # just a nicer fallback when Blender exposes the modifier.
        pass


def export_obj(mesh_object: bpy.types.Object, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.object.select_all(action="DESELECT")
    mesh_object.select_set(True)
    bpy.context.view_layer.objects.active = mesh_object

    if hasattr(bpy.ops.wm, "obj_export"):
        kwargs = {
            "filepath": str(output_path),
            "export_selected_objects": True,
            "export_materials": False,
            "export_normals": False,
            "export_uv": False,
            "export_colors": False,
            "forward_axis": "NEGATIVE_Y",
            "up_axis": "Z",
        }
        try:
            bpy.ops.wm.obj_export(**kwargs, export_triangulated_mesh=True)
        except TypeError:
            bpy.ops.wm.obj_export(**kwargs)
    else:
        bpy.ops.export_scene.obj(
            filepath=str(output_path),
            use_selection=True,
            use_materials=False,
            axis_forward="-Y",
            axis_up="Z",
        )


def parse_obj_vertices(obj_path: Path) -> list[Vector]:
    vertices: list[Vector] = []
    with obj_path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if not line.startswith("v "):
                continue
            parts = line.split()
            if len(parts) >= 4:
                vertices.append(Vector((float(parts[1]), float(parts[2]), float(parts[3]))))
    return vertices


def nearest_unique_marker_vertices(
    markers: list[TopcodeMarker],
    vertices: list[Vector],
) -> tuple[dict[int, list[int]], float]:
    assignments: dict[int, list[int]] = {}
    used_vertices: set[int] = set()
    max_distance = 0.0

    ranked_markers = sorted(
        enumerate(markers),
        key=lambda item: min((item[1].co - vertex).length_squared for vertex in vertices),
    )
    for _marker_index, marker in ranked_markers:
        best_index = None
        best_distance_sq = math.inf
        for vertex_index, vertex in enumerate(vertices, start=1):
            if vertex_index in used_vertices:
                continue
            distance_sq = (marker.co - vertex).length_squared
            if distance_sq < best_distance_sq:
                best_index = vertex_index
                best_distance_sq = distance_sq
        if best_index is None:
            raise RuntimeError("Reduced mesh has fewer vertices than topcode markers")
        used_vertices.add(best_index)
        assignments.setdefault(best_index, []).append(marker.topcode)
        max_distance = max(max_distance, math.sqrt(best_distance_sq))

    return assignments, max_distance


def inject_topcode_markers(
    obj_path: Path,
    markers: list[TopcodeMarker],
) -> float:
    vertices = parse_obj_vertices(obj_path)
    if not vertices:
        raise RuntimeError(f"No vertices exported in {obj_path}")

    assignments, max_distance = nearest_unique_marker_vertices(markers, vertices)
    lines = obj_path.read_text(encoding="utf-8", errors="replace").splitlines()

    vertex_index = 0
    rewritten: list[str] = []
    for line in lines:
        if TOPCODE_RE.match(line):
            continue
        if line.startswith("v "):
            vertex_index += 1
            for topcode in assignments.get(vertex_index, []):
                rewritten.append(f"# topcode_marker {topcode}")
        rewritten.append(line)

    obj_path.write_text("\n".join(rewritten) + "\n", encoding="utf-8")
    return max_distance


def reduce_obj(
    obj_path: Path,
    output_path: Path,
    target_faces: int,
    min_ratio: float,
) -> dict[str, str]:
    markers = parse_obj_markers(obj_path)
    material_path = find_material_path(obj_path)
    source_faces = count_obj_faces(obj_path)
    if source_faces <= 0:
        raise RuntimeError("OBJ has no faces")

    clear_scene()
    mesh_object = import_obj(obj_path)

    ratio = min(1.0, max(min_ratio, target_faces / source_faces))
    if ratio < 0.999:
        decimate_mesh(mesh_object, ratio)
        trim_to_target_faces(mesh_object, target_faces)
    smooth_mesh_shading(mesh_object)

    export_obj(mesh_object, output_path)
    marker_max_distance = inject_topcode_markers(output_path, markers)
    material_file = apply_material_reference(output_path, material_path)
    output_faces = count_obj_faces(output_path)

    return {
        "avatar": obj_path.name,
        "status": "ok",
        "source_faces": str(source_faces),
        "output_faces": str(output_faces),
        "ratio": f"{ratio:.5f}",
        "topcodes": str(len(markers)),
        "marker_max_distance": f"{marker_max_distance:.6f}",
        "material": material_file,
        "output_path": str(output_path),
        "warnings": "",
    }


def error_row(obj_path: Path, message: str) -> dict[str, str]:
    return {
        "avatar": obj_path.name,
        "status": "error",
        "source_faces": "",
        "output_faces": "",
        "ratio": "",
        "topcodes": "",
        "marker_max_distance": "",
        "material": "",
        "output_path": "",
        "warnings": message,
    }


def write_report(report_path: Path, rows: list[dict[str, str]]) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = [
            "avatar",
            "status",
            "source_faces",
            "output_faces",
            "ratio",
            "topcodes",
            "marker_max_distance",
            "material",
            "output_path",
            "warnings",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    args = parse_args()
    input_dir = args.input_dir.resolve()
    output_dir = args.output_dir.resolve()
    report_path = args.report_path.resolve()

    if args.target_faces <= 0:
        print("--target-faces must be greater than 0")
        return 1
    if not input_dir.exists():
        print(f"Input directory does not exist: {input_dir}")
        return 1

    obj_paths = sorted(input_dir.glob("*.obj"))
    if not obj_paths:
        print(f"No OBJ files found in {input_dir}")
        return 1

    rows: list[dict[str, str]] = []
    for obj_path in obj_paths:
        print(f"[reduce] Processing {obj_path.name}")
        try:
            row = reduce_obj(
                obj_path,
                output_dir / obj_path.name,
                args.target_faces,
                args.min_ratio,
            )
            print(
                f"[reduce] {obj_path.name}: "
                f"{row['source_faces']} -> {row['output_faces']} faces"
            )
        except Exception as exc:  # noqa: BLE001
            row = error_row(obj_path, str(exc))
            print(f"[reduce] Failed {obj_path.name}: {exc}")
        rows.append(row)

    write_report(report_path, rows)
    failures = [row for row in rows if row["status"] != "ok"]
    print(f"[reduce] Wrote report: {report_path}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
