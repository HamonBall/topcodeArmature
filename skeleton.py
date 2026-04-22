#!/usr/bin/env python3
"""
Create a skeleton rig for topcode-annotated avatar OBJ files.

Run from Blender in background mode:

    blender --background --python skeleton_rig.py -- \
        --input-dir "C:\path\to\armature\input" \
        --output-dir "C:\path\to\armature\output\armature_smooth"

The script reads `# topcode_marker <id>` comments directly from each OBJ,
imports the mesh into Blender, derives the armature landmarks described in
`instructions.md`, creates a consistent armature, parents the mesh with
automatic weights, and saves one `.blend` file per source OBJ.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree


REQUIRED_TOPCODES = {
    10: "Crc",
    14: "CrotchBc",
    61: "ShldrRi",
    79: "ShldrLe",
    87: "UpperArmRi_A",
    91: "UpperArmRi_B",
    93: "UpperArmLe_A",
    103: "UpperArmLe_B",
    107: "ElbRi",
    109: "ElbLe",
    115: "WrPRi",
    117: "WrPLe",
    185: "KnCRi",
    199: "KnCLe",
    203: "OutAnkRi",
    205: "OutAnkLe",
}

BONE_NAMES = [
    "spine",
    "hip_right",
    "knee_right",
    "ankle_right",
    "foot_right",
    "hip_left",
    "knee_left",
    "ankle_left",
    "foot_left",
    "shoulder_right",
    "upper_arm_right",
    "elbow_right",
    "wrist_right",
    "hand_right",
    "shoulder_left",
    "upper_arm_left",
    "elbow_left",
    "wrist_left",
    "hand_left",
]

TOPCODE_RE = re.compile(r"^#\s*topcode_marker\s+(\d+)\s*$")


@dataclass(frozen=True)
class TopcodeMarker:
    topcode: int
    vertex_index: int


def blender_args() -> list[str]:
    if "--" not in sys.argv:
        return []
    return sys.argv[sys.argv.index("--") + 1 :]


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=script_dir / "input")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=script_dir / "output" / "armature_smooth",
    )
    parser.add_argument(
        "--obj-output-dir",
        type=Path,
        default=script_dir / "output" / "output_smooth",
    )
    parser.add_argument(
        "--report-path",
        type=Path,
        default=script_dir / "output" / "armature_smooth" / "skeleton_report.csv",
    )
    return parser.parse_args(blender_args())


def parse_obj_topcodes(obj_path: Path) -> list[TopcodeMarker]:
    markers: list[TopcodeMarker] = []
    pending_topcode: int | None = None
    vertex_index = 0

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
                raise ValueError(f"Malformed vertex at index {vertex_index + 1}")
            vertex_index += 1
            if pending_topcode is not None:
                markers.append(TopcodeMarker(pending_topcode, vertex_index - 1))
            pending_topcode = None

    return markers


def clear_scene() -> None:
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    for block_list in (
        bpy.data.meshes,
        bpy.data.armatures,
        bpy.data.materials,
        bpy.data.images,
    ):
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

    # Some Blender OBJ imports still leave the mesh object rotated by +90° on X.
    # The source avatars are already Z-up, so normalize the object transform here
    # to keep mesh space aligned with topcode coordinates and generated bones.
    if abs(mesh_object.rotation_euler.x - math.radians(90.0)) < 1e-3:
        mesh_object.rotation_euler.x = 0.0
    if abs(mesh_object.rotation_euler.y) < 1e-6:
        mesh_object.rotation_euler.y = 0.0
    if abs(mesh_object.rotation_euler.z) < 1e-6:
        mesh_object.rotation_euler.z = 0.0

    bpy.context.view_layer.objects.active = mesh_object
    bpy.context.view_layer.update()
    return mesh_object


def mesh_vertices_world(mesh_object: bpy.types.Object) -> list[Vector]:
    matrix = mesh_object.matrix_world
    return [matrix @ vertex.co for vertex in mesh_object.data.vertices]


def build_bvh(mesh_object: bpy.types.Object) -> BVHTree:
    mesh = mesh_object.data
    mesh.calc_loop_triangles()
    vertices = mesh_vertices_world(mesh_object)
    polygons = [tuple(triangle.vertices) for triangle in mesh.loop_triangles]
    return BVHTree.FromPolygons(vertices, polygons)


def topcodes_from_markers(
    markers: list[TopcodeMarker],
    vertices: list[Vector],
) -> dict[int, Vector]:
    topcodes: dict[int, Vector] = {}
    for marker in markers:
        if marker.vertex_index >= len(vertices):
            raise ValueError(
                f"Topcode {marker.topcode} references missing vertex index "
                f"{marker.vertex_index + 1}"
            )
        topcodes[marker.topcode] = vertices[marker.vertex_index].copy()
    return topcodes


def _mid(a: Vector, b: Vector) -> Vector:
    return (a + b) * 0.5


def _dist2(a: Vector, b: Vector) -> float:
    delta = a - b
    return delta.x * delta.x + delta.y * delta.y + delta.z * delta.z


def detect_side_sign(topcodes: dict[int, Vector]) -> float:
    pairs = [
        (61, 79),
        (107, 109),
        (115, 117),
        (185, 199),
        (203, 205),
    ]
    score = 0.0
    count = 0
    for right_id, left_id in pairs:
        if right_id in topcodes and left_id in topcodes:
            score += topcodes[right_id].x - topcodes[left_id].x
            count += 1
    if count == 0:
        return 1.0
    return 1.0 if score >= 0.0 else -1.0


def average(points: list[Vector]) -> Vector:
    if not points:
        raise ValueError("Cannot average an empty point list")
    total = Vector((0.0, 0.0, 0.0))
    for point in points:
        total += point
    return total / len(points)


def ray_cast_surface(
    bvh: BVHTree,
    origin: Vector,
    direction: Vector,
    *,
    max_distance: float,
) -> Vector | None:
    hit, _normal, _index, _distance = bvh.ray_cast(
        origin,
        direction.normalized(),
        max_distance,
    )
    return hit.copy() if hit is not None else None


def median(values: list[float]) -> float:
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) * 0.5


def outer_surface_upper_arm(
    vertices: list[Vector],
    bvh: BVHTree,
    midpoint: Vector,
    side_sign: float,
) -> Vector:
    y_tol = 0.08
    z_tol = 0.04
    local_band = [
        vertex
        for vertex in vertices
        if abs(vertex.y - midpoint.y) <= y_tol
        and abs(vertex.z - midpoint.z) <= z_tol
    ]
    if not local_band:
        local_band = [
            vertex
            for vertex in vertices
            if abs(vertex.y - midpoint.y) <= y_tol * 1.5
            and abs(vertex.z - midpoint.z) <= z_tol * 1.5
        ]
    if not local_band:
        return midpoint

    center = average(local_band)
    origin = Vector((center.x, center.y, midpoint.z))
    surface = ray_cast_surface(
        bvh,
        origin,
        Vector((side_sign, 0.0, 0.0)),
        max_distance=0.5,
    )
    if surface is not None:
        # Keep the topcode-derived level exactly and place the joint just inside
        # the skin to avoid visibly floating outside the mesh.
        return Vector((surface.x - side_sign * 0.003, surface.y, midpoint.z))

    fallback = max(local_band, key=lambda vertex: side_sign * vertex.x)
    return Vector((fallback.x, center.y, midpoint.z))


def hip_surface_point(
    vertices: list[Vector],
    bvh: BVHTree,
    hip_center: Vector,
    side_sign: float,
    scale: float,
) -> Vector:
    skip_distance = 0.16 * scale
    ray_origin = Vector(
        (hip_center.x + side_sign * skip_distance, hip_center.y, hip_center.z)
    )
    ray_hit = ray_cast_surface(
        bvh,
        ray_origin,
        Vector((side_sign, 0.0, 0.0)),
        max_distance=max(0.35, 0.7 * scale),
    )
    if ray_hit is not None:
        return Vector((ray_hit.x, hip_center.y, hip_center.z))

    y_tol = max(0.015, 0.04 * scale)
    z_tol = max(0.015, 0.04 * scale)

    side_band = [
        vertex
        for vertex in vertices
        if side_sign * (vertex.x - hip_center.x) > 0.0
        and abs(vertex.y - hip_center.y) <= y_tol
        and abs(vertex.z - hip_center.z) <= z_tol
    ]
    if side_band:
        edge = max(
            side_band,
            key=lambda vertex: (
                side_sign * vertex.x,
                -abs(vertex.y - hip_center.y) - abs(vertex.z - hip_center.z),
            ),
        )
        return Vector((edge.x, hip_center.y, hip_center.z))

    wider_band = [
        vertex
        for vertex in vertices
        if side_sign * (vertex.x - hip_center.x) > 0.0
        and abs(vertex.y - hip_center.y) <= y_tol * 2.0
        and abs(vertex.z - hip_center.z) <= z_tol * 2.0
    ]
    if wider_band:
        edge = max(
            wider_band,
            key=lambda vertex: (
                side_sign * vertex.x,
                -abs(vertex.y - hip_center.y) - abs(vertex.z - hip_center.z),
            ),
        )
        return Vector((edge.x, hip_center.y, hip_center.z))

    return Vector((hip_center.x + side_sign * 0.12, hip_center.y, hip_center.z))


def ensure_distance(start: Vector, end: Vector, fallback: Vector) -> Vector:
    if (end - start).length > 1e-4:
        return end
    return start + fallback


def derive_landmarks(
    vertices: list[Vector],
    bvh: BVHTree,
    topcodes: dict[int, Vector],
) -> dict[str, Vector]:
    missing = sorted(set(REQUIRED_TOPCODES) - set(topcodes))
    if missing:
        names = ", ".join(f"{code}:{REQUIRED_TOPCODES[code]}" for code in missing)
        raise ValueError(f"Missing required topcodes: {names}")

    landmarks: dict[str, Vector] = {}
    right_side_sign = detect_side_sign(topcodes)
    left_side_sign = -right_side_sign

    landmarks["shoulder_right"] = topcodes[61]
    landmarks["shoulder_left"] = topcodes[79]
    landmarks["upper_arm_right"] = outer_surface_upper_arm(
        vertices,
        bvh,
        _mid(topcodes[87], topcodes[91]),
        right_side_sign,
    )
    landmarks["upper_arm_left"] = outer_surface_upper_arm(
        vertices,
        bvh,
        _mid(topcodes[93], topcodes[103]),
        left_side_sign,
    )
    landmarks["elbow_right"] = topcodes[107]
    landmarks["elbow_left"] = topcodes[109]
    landmarks["wrist_right"] = topcodes[115]
    landmarks["wrist_left"] = topcodes[117]

    hand_halfbox = 0.18
    for wrist_tc, side, side_sign in (
        (115, "right", right_side_sign),
        (117, "left", left_side_sign),
    ):
        wrist = topcodes[wrist_tc]
        candidates = [
            vertex
            for vertex in vertices
            if abs(vertex.x - wrist.x) <= hand_halfbox
            and abs(vertex.y - wrist.y) <= hand_halfbox
            and abs(vertex.z - wrist.z) <= hand_halfbox
            and side_sign * (vertex.x - wrist.x) >= -0.03
        ]
        if not candidates:
            candidates = vertices

        fingertip = max(
            candidates,
            key=lambda vertex: (
                (vertex - wrist).length,
                -vertex.z,
                side_sign * vertex.x,
            ),
        )
        landmarks[f"hand_{side}"] = _mid(wrist, fingertip)

    hip_center = _mid(topcodes[10], topcodes[14])
    landmarks["hip_center"] = hip_center

    def vlen(a: Vector, b: Vector) -> float:
        return math.sqrt(_dist2(a, b))

    if 61 in topcodes and 79 in topcodes:
        scale = vlen(topcodes[61], topcodes[79])
    else:
        xs = [vertex.x for vertex in vertices]
        scale = (max(xs) - min(xs)) if xs else 0.5
    scale = max(scale, 0.20)

    def lateral_surface(side_sign: float) -> Vector:
        return hip_surface_point(vertices, bvh, hip_center, side_sign, scale)

    landmarks["hip_right"] = lateral_surface(right_side_sign)
    landmarks["hip_left"] = lateral_surface(left_side_sign)
    landmarks["knee_right"] = topcodes[185]
    landmarks["knee_left"] = topcodes[199]

    ankle_z_tol = 0.02
    for tc_id, side, side_sign in (
        (203, "right", right_side_sign),
        (205, "left", left_side_sign),
    ):
        pos = topcodes[tc_id]
        band = [
            vertex
            for vertex in vertices
            if abs(vertex.z - pos.z) < ankle_z_tol and side_sign * vertex.x > 0.0
        ]
        if not band:
            band = vertices
        landmarks[f"ankle_{side}"] = min(band, key=lambda vertex: vertex.y)

    for side in ("right", "left"):
        ankle = landmarks[f"ankle_{side}"]
        landmarks[f"foot_{side}"] = Vector((ankle.x, ankle.y, 0.0))

    shoulder_center = _mid(landmarks["shoulder_right"], landmarks["shoulder_left"])
    landmarks["spine_head"] = Vector(
        (shoulder_center.x, shoulder_center.y, shoulder_center.z)
    )

    return landmarks


def create_armature(name: str, landmarks: dict[str, Vector]) -> bpy.types.Object:
    armature_data = bpy.data.armatures.new(f"{name}_Armature")
    armature_object = bpy.data.objects.new(f"{name}_Armature", armature_data)
    bpy.context.scene.collection.objects.link(armature_object)

    bpy.context.view_layer.objects.active = armature_object
    armature_object.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")

    edit_bones = armature_data.edit_bones

    def add_bone(bone_name: str, head: Vector, tail: Vector, parent: str | None) -> None:
        bone = edit_bones.new(bone_name)
        bone.head = head
        bone.tail = ensure_distance(head, tail, Vector((0.0, 0.0, 0.05)))
        if parent is not None:
            bone.parent = edit_bones[parent]
            if (bone.head - bone.parent.tail).length < 1e-4:
                bone.use_connect = True

    add_bone("spine", landmarks["hip_center"], landmarks["spine_head"], None)

    add_bone("hip_right", landmarks["hip_center"], landmarks["hip_right"], "spine")
    add_bone("knee_right", landmarks["hip_right"], landmarks["knee_right"], "hip_right")
    add_bone(
        "ankle_right",
        landmarks["knee_right"],
        landmarks["ankle_right"],
        "knee_right",
    )
    add_bone(
        "foot_right",
        landmarks["ankle_right"],
        landmarks["foot_right"],
        "ankle_right",
    )

    add_bone("hip_left", landmarks["hip_center"], landmarks["hip_left"], "spine")
    add_bone("knee_left", landmarks["hip_left"], landmarks["knee_left"], "hip_left")
    add_bone(
        "ankle_left",
        landmarks["knee_left"],
        landmarks["ankle_left"],
        "knee_left",
    )
    add_bone(
        "foot_left",
        landmarks["ankle_left"],
        landmarks["foot_left"],
        "ankle_left",
    )

    add_bone(
        "shoulder_right",
        landmarks["spine_head"],
        landmarks["shoulder_right"],
        "spine",
    )
    add_bone(
        "upper_arm_right",
        landmarks["shoulder_right"],
        landmarks["upper_arm_right"],
        "shoulder_right",
    )
    add_bone(
        "elbow_right",
        landmarks["upper_arm_right"],
        landmarks["elbow_right"],
        "upper_arm_right",
    )
    add_bone(
        "wrist_right",
        landmarks["elbow_right"],
        landmarks["wrist_right"],
        "elbow_right",
    )
    add_bone(
        "hand_right",
        landmarks["wrist_right"],
        landmarks["hand_right"],
        "wrist_right",
    )

    add_bone(
        "shoulder_left",
        landmarks["spine_head"],
        landmarks["shoulder_left"],
        "spine",
    )
    add_bone(
        "upper_arm_left",
        landmarks["shoulder_left"],
        landmarks["upper_arm_left"],
        "shoulder_left",
    )
    add_bone(
        "elbow_left",
        landmarks["upper_arm_left"],
        landmarks["elbow_left"],
        "upper_arm_left",
    )
    add_bone(
        "wrist_left",
        landmarks["elbow_left"],
        landmarks["wrist_left"],
        "elbow_left",
    )
    add_bone(
        "hand_left",
        landmarks["wrist_left"],
        landmarks["hand_left"],
        "wrist_left",
    )

    bpy.ops.object.mode_set(mode="OBJECT")
    armature_object.select_set(False)
    return armature_object


def parent_with_weights(mesh_object: bpy.types.Object, armature_object: bpy.types.Object) -> str:
    bpy.ops.object.select_all(action="DESELECT")
    mesh_object.select_set(True)
    armature_object.select_set(True)
    bpy.context.view_layer.objects.active = armature_object

    try:
        bpy.ops.object.parent_set(type="ARMATURE_AUTO")
        return "automatic"
    except RuntimeError:
        modifier = mesh_object.modifiers.new(name="Armature", type="ARMATURE")
        modifier.object = armature_object
        return "modifier_only"


def attach_topcodes(mesh_object: bpy.types.Object, topcodes: dict[int, Vector]) -> None:
    payload = {
        str(code): [round(vector.x, 6), round(vector.y, 6), round(vector.z, 6)]
        for code, vector in sorted(topcodes.items())
    }
    mesh_object["topcode_markers_json"] = json.dumps(payload, separators=(",", ":"))


def save_blend(output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(output_path))


def export_obj(mesh_object: bpy.types.Object, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.object.select_all(action="DESELECT")
    mesh_object.select_set(True)
    bpy.context.view_layer.objects.active = mesh_object

    if hasattr(bpy.ops.wm, "obj_export"):
        bpy.ops.wm.obj_export(
            filepath=str(output_path),
            export_selected_objects=True,
            export_materials=False,
            forward_axis="NEGATIVE_Y",
            up_axis="Z",
        )
    else:
        bpy.ops.export_scene.obj(
            filepath=str(output_path),
            use_selection=True,
            use_materials=False,
            axis_forward="-Y",
            axis_up="Z",
        )


def process_avatar(
    obj_path: Path,
    output_dir: Path,
    obj_output_dir: Path,
) -> dict[str, str]:
    clear_scene()
    markers = parse_obj_topcodes(obj_path)
    mesh_object = import_obj(obj_path)
    vertices = mesh_vertices_world(mesh_object)
    bvh = build_bvh(mesh_object)
    topcodes = topcodes_from_markers(markers, vertices)
    landmarks = derive_landmarks(vertices, bvh, topcodes)
    armature_object = create_armature(obj_path.stem, landmarks)
    weight_method = parent_with_weights(mesh_object, armature_object)
    attach_topcodes(mesh_object, topcodes)

    blend_path = output_dir / f"{obj_path.stem}.blend"
    exported_obj_path = obj_output_dir / f"{obj_path.stem}.obj"
    export_obj(mesh_object, exported_obj_path)
    save_blend(blend_path)

    return {
        "avatar": obj_path.name,
        "status": "ok",
        "topcodes_found": str(len(markers)),
        "bone_count": str(len(BONE_NAMES)),
        "weight_method": weight_method,
        "output_path": str(blend_path),
        "warnings": f"exported_obj={exported_obj_path}",
    }


def error_row(obj_path: Path, message: str) -> dict[str, str]:
    return {
        "avatar": obj_path.name,
        "status": "error",
        "topcodes_found": "",
        "bone_count": "",
        "weight_method": "",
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
                "topcodes_found",
                "bone_count",
                "weight_method",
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
    obj_output_dir = args.obj_output_dir.resolve()
    report_path = args.report_path.resolve()

    if not input_dir.exists():
        print(f"Input directory does not exist: {input_dir}")
        return 1

    rows: list[dict[str, str]] = []
    obj_paths = sorted(input_dir.glob("*.obj"))
    if not obj_paths:
        print(f"No OBJ files found in {input_dir}")
        return 1

    for obj_path in obj_paths:
        print(f"[rig] Processing {obj_path.name}")
        try:
            row = process_avatar(obj_path, output_dir, obj_output_dir)
            print(f"[rig] Saved {row['output_path']}")
        except Exception as exc:  # noqa: BLE001
            row = error_row(obj_path, str(exc))
            print(f"[rig] Failed {obj_path.name}: {exc}")
        rows.append(row)

    write_report(report_path, rows)
    failures = [row for row in rows if row["status"] != "ok"]
    print(f"[rig] Wrote report: {report_path}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
