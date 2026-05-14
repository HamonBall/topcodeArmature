#!/usr/bin/env python3
r"""
Create a skeleton rig for topcode-annotated avatar OBJ files.

Run from Blender in background mode:

    blender --background --python skeleton_rig.py -- \
        --input-dir "C:\path\to\armature\input" \
        --output-dir "C:\path\to\armature\output\armature_weights"

The script reads `# topcode_marker <id>` comments directly from each OBJ,
imports the mesh into Blender, derives armature landmarks from topcodes,
creates a consistent armature, parents the mesh with deterministic weights,
and saves one `.blend` file per source OBJ.
"""

from __future__ import annotations

import argparse
import csv
import heapq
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
ROOT_DIR = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class TopcodeMarker:
    topcode: int
    vertex_index: int


def blender_args() -> list[str]:
    if "--" not in sys.argv:
        return []
    return sys.argv[sys.argv.index("--") + 1 :]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=ROOT_DIR / "input")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT_DIR / "output" / "armature_weights",
    )
    parser.add_argument(
        "--report-path",
        type=Path,
        default=ROOT_DIR / "output" / "armature_weights" / "skeleton_report.csv",
    )
    parser.add_argument(
        "--weight-method",
        choices=("deterministic", "legacy"),
        default="deterministic",
        help="deterministic assigns topcode-derived body-part weights directly; legacy keeps the old automatic-weight cleanup fallback.",
    )
    parser.add_argument(
        "--enable-ik-controls",
        action="store_true",
        help="Create IK target controls. Disabled by default so limb bones behave like a direct FK doll rig.",
    )
    parser.add_argument(
        "--weight-style",
        choices=("doll", "smooth"),
        default="doll",
        help="doll assigns one dominant deform bone per vertex after region cleanup; smooth preserves blended weights.",
    )
    parser.add_argument(
        "--landmark-overrides",
        type=Path,
        default=ROOT_DIR / "landmark_overrides.csv",
        help="Optional CSV with columns avatar,landmark,x,y,z for manual landmark fixes.",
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


def parse_landmark_overrides(path: Path) -> dict[str, dict[str, Vector]]:
    if not path.exists():
        return {}

    overrides: dict[str, dict[str, Vector]] = {}
    with path.open("r", newline="", encoding="utf-8", errors="replace") as handle:
        reader = csv.DictReader(handle)
        required = {"avatar", "landmark", "x", "y", "z"}
        if reader.fieldnames is None or not required.issubset(set(reader.fieldnames)):
            raise ValueError(
                f"{path} must contain columns: avatar,landmark,x,y,z"
            )
        for row in reader:
            avatar = (row.get("avatar") or "").strip()
            landmark = (row.get("landmark") or "").strip()
            if not avatar or not landmark:
                continue
            try:
                point = Vector((
                    float(row["x"]),
                    float(row["y"]),
                    float(row["z"]),
                ))
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid landmark override for {avatar}:{landmark}"
                ) from exc
            overrides.setdefault(avatar, {})[landmark] = point
    return overrides


def apply_landmark_overrides(
    avatar_name: str,
    landmarks: dict[str, Vector],
    overrides: dict[str, dict[str, Vector]],
) -> list[str]:
    avatar_overrides = overrides.get(avatar_name) or overrides.get(Path(avatar_name).stem)
    if not avatar_overrides:
        return []

    applied: list[str] = []
    for landmark, point in avatar_overrides.items():
        if landmark not in landmarks:
            raise ValueError(f"Unknown landmark override: {avatar_name}:{landmark}")
        landmarks[landmark] = point.copy()
        applied.append(landmark)
    return applied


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
        # Keep the visible/control hand bone at the topcode-defined midpoint.
        # Weighting code extends this vector again to cover the fingertips.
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
    add_bone("knee_right", landmarks["hip_right"], landmarks["knee_right"], "spine")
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
    add_bone("knee_left", landmarks["hip_left"], landmarks["knee_left"], "spine")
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
        "spine",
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
        "spine",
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
    for helper_name in ("shoulder_right", "shoulder_left", "hip_right", "hip_left"):
        bone = armature_data.bones.get(helper_name)
        if bone is not None:
            bone.use_deform = False
    armature_object.select_set(False)
    return armature_object


def add_doll_ik_controls(armature_object: bpy.types.Object) -> int:
    control_specs = [
        ("CTRL_hand_right", "hand_right", 4),
        ("CTRL_hand_left", "hand_left", 4),
        ("CTRL_foot_right", "foot_right", 3),
        ("CTRL_foot_left", "foot_left", 3),
    ]
    elbow_pole_specs = [
        ("CTRL_elbow_right", "elbow_right"),
        ("CTRL_elbow_left", "elbow_left"),
    ]

    armature_object.show_in_front = True

    bpy.ops.object.select_all(action="DESELECT")
    armature_object.select_set(True)
    bpy.context.view_layer.objects.active = armature_object
    bpy.ops.object.mode_set(mode="EDIT")

    edit_bones = armature_object.data.edit_bones
    added = 0

    def add_control_bone(name: str, head: Vector, tail: Vector) -> None:
        nonlocal added
        if name in edit_bones:
            return
        bone = edit_bones.new(name)
        bone.head = head
        bone.tail = ensure_distance(head, tail, Vector((0.0, 0.0, 0.08)))
        bone.use_deform = False
        added += 1

    shoulder_points: list[Vector] = []
    for name in ("shoulder_right", "shoulder_left"):
        bone = edit_bones.get(name)
        if bone is not None:
            shoulder_points.append(bone.head.copy())
            shoulder_points.append(bone.tail.copy())
    torso_center = average(shoulder_points) if shoulder_points else Vector((0.0, 0.0, 0.0))
    reach_specs: dict[str, dict[str, float | str]] = {}

    for ctrl_name, end_bone_name, chain_count in control_specs:
        end_bone = edit_bones.get(end_bone_name)
        if end_bone is None:
            continue
        head = end_bone.tail.copy()
        tail = head + Vector((0.0, 0.0, 0.12))
        add_control_bone(ctrl_name, head, tail)

        chain_bones = []
        chain_bone = end_bone
        for _ in range(max(1, chain_count)):
            if chain_bone is None:
                break
            chain_bones.append(chain_bone)
            chain_bone = chain_bone.parent
        if chain_bones:
            root_bone = chain_bones[-1]
            anchor_name = f"{ctrl_name}_anchor"
            anchor_head = root_bone.head.copy()
            anchor_tail = anchor_head + Vector((0.0, 0.0, 0.08))
            add_control_bone(anchor_name, anchor_head, anchor_tail)
            reach_specs[ctrl_name] = {
                "anchor": anchor_name,
                "distance": sum((bone.tail - bone.head).length for bone in chain_bones) * 1.02,
            }

    for ctrl_name, elbow_bone_name in elbow_pole_specs:
        elbow_bone = edit_bones.get(elbow_bone_name)
        if elbow_bone is None:
            continue
        elbow_mid = (elbow_bone.head + elbow_bone.tail) * 0.5
        inward = torso_center - elbow_mid
        inward.z = 0.0
        if inward.length > 1e-6:
            inward.normalize()
        arm_span = abs(elbow_mid.x - torso_center.x)
        pole_distance = max(0.04, min(0.14, arm_span * 0.35))
        head = elbow_mid + inward * pole_distance
        head.y = (head.y + torso_center.y) * 0.5
        tail = head + Vector((0.0, 0.0, 0.12))
        add_control_bone(ctrl_name, head, tail)

    bpy.ops.object.mode_set(mode="POSE")

    def chain_pose_names(end_pose_bone, chain_count: int) -> list[str]:
        names = []
        pose_bone = end_pose_bone
        for _ in range(max(1, chain_count)):
            if pose_bone is None:
                break
            names.append(pose_bone.name)
            pose_bone = pose_bone.parent
        return names

    def snapshot_chain(names: list[str]) -> dict[str, tuple[Vector, Vector]]:
        bpy.context.view_layer.update()
        snap: dict[str, tuple[Vector, Vector]] = {}
        for name in names:
            pose_bone = armature_object.pose.bones.get(name)
            if pose_bone is not None:
                snap[name] = (pose_bone.head.copy(), pose_bone.tail.copy())
        return snap

    def chain_delta(names: list[str], baseline: dict[str, tuple[Vector, Vector]]) -> float:
        bpy.context.view_layer.update()
        total = 0.0
        for name in names:
            pose_bone = armature_object.pose.bones.get(name)
            if pose_bone is None or name not in baseline:
                continue
            base_head, base_tail = baseline[name]
            total += (pose_bone.head - base_head).length
            total += (pose_bone.tail - base_tail).length
        return total

    def tune_pole_angle(ik, end_pose_bone, chain_count: int) -> None:
        names = chain_pose_names(end_pose_bone, chain_count)
        old_mute = ik.mute
        ik.mute = True
        baseline = snapshot_chain(names)
        ik.mute = False

        candidates = [(-math.pi + (2.0 * math.pi * i / 72.0)) for i in range(73)]
        best_angle = 0.0
        best_score = float("inf")
        for angle in candidates:
            ik.pole_angle = angle
            score = chain_delta(names, baseline)
            if score < best_score:
                best_score = score
                best_angle = angle

        step = math.radians(5.0)
        for _ in range(3):
            local_candidates = [best_angle + step * i for i in range(-4, 5)]
            for angle in local_candidates:
                wrapped = math.atan2(math.sin(angle), math.cos(angle))
                ik.pole_angle = wrapped
                score = chain_delta(names, baseline)
                if score < best_score:
                    best_score = score
                    best_angle = wrapped
            step *= 0.25

        ik.pole_angle = best_angle
        ik.mute = old_mute
        bpy.context.view_layer.update()

    def add_reach_limit(ctrl_name: str) -> None:
        spec = reach_specs.get(ctrl_name)
        ctrl_pose_bone = armature_object.pose.bones.get(ctrl_name)
        if spec is None or ctrl_pose_bone is None:
            return
        limit = ctrl_pose_bone.constraints.get(f"LIMIT_REACH_{ctrl_name}")
        if limit is None:
            limit = ctrl_pose_bone.constraints.new(type="LIMIT_DISTANCE")
            limit.name = f"LIMIT_REACH_{ctrl_name}"
        limit.target = armature_object
        limit.subtarget = str(spec["anchor"])
        limit.distance = float(spec["distance"])
        limit.limit_mode = "LIMITDIST_INSIDE"
        limit.owner_space = "WORLD"
        limit.target_space = "WORLD"
        limit.influence = 1.0

    for ctrl_name, end_bone_name, chain_count in control_specs:
        if ctrl_name not in armature_object.pose.bones or end_bone_name not in armature_object.pose.bones:
            continue
        add_reach_limit(ctrl_name)
        end_pose_bone = armature_object.pose.bones[end_bone_name]
        ik = end_pose_bone.constraints.get(f"IK_{ctrl_name}")
        if ik is None:
            ik = end_pose_bone.constraints.new(type="IK")
            ik.name = f"IK_{ctrl_name}"
            ik.target = armature_object
            ik.subtarget = ctrl_name
            ik.chain_count = chain_count
            ik.use_stretch = False
            ik.iterations = 32

        pole_name = None
        if ctrl_name == "CTRL_hand_right":
            pole_name = "CTRL_elbow_right"
        elif ctrl_name == "CTRL_hand_left":
            pole_name = "CTRL_elbow_left"
        if pole_name and pole_name in armature_object.pose.bones:
            ik.pole_target = armature_object
            ik.pole_subtarget = pole_name
            tune_pole_angle(ik, end_pose_bone, chain_count)

    bpy.ops.object.mode_set(mode="OBJECT")
    return added


def lock_deform_bone_locations(armature_object: bpy.types.Object) -> None:
    for bone_name in BONE_NAMES:
        pose_bone = armature_object.pose.bones.get(bone_name)
        if pose_bone is None:
            continue
        pose_bone.lock_location = (True, True, True)


def point_to_segment_distance(point: Vector, start: Vector, end: Vector) -> float:
    segment = end - start
    length_sq = segment.length_squared
    if length_sq <= 1e-12:
        return (point - start).length
    t = max(0.0, min(1.0, (point - start).dot(segment) / length_sq))
    closest = start + segment * t
    return (point - closest).length


def segment_axis_projection(point: Vector, start: Vector, end: Vector) -> tuple[float, float]:
    segment = end - start
    length = segment.length
    if length <= 1e-12:
        return 0.0, 0.0
    axis = segment / length
    return (point - start).dot(axis), length


def weight_multiplier_for_bone(
    bone_name: str,
    point: Vector,
    start: Vector,
    end: Vector,
) -> float:
    projection, length = segment_axis_projection(point, start, end)
    if bone_name.startswith("hand_"):
        # Keep hand influence mostly in front of the wrist and extend it
        # beyond the short hand bone so fingertips stay with the hand.
        if projection < -0.10 * length:
            return 0.03
        if projection < 0.0:
            return 0.15
        if projection <= 2.20 * length:
            return 2.40
        return 1.0

    if bone_name.startswith("wrist_"):
        # Forearm should taper off aggressively once the point is in the hand.
        if projection > 1.25 * length:
            return 0.01
        if projection > 1.05 * length:
            return 0.08
        if projection > 0.90 * length:
            return 0.25
        return 1.0

    if bone_name.startswith("elbow_"):
        # Keep elbow/forearm from holding onto palm or fingertips.
        if projection > 1.05 * length:
            return 0.02
        return 1.0

    return 1.0


def deform_bone_segments(armature_object: bpy.types.Object) -> dict[str, tuple[Vector, Vector, float]]:
    segments: dict[str, tuple[Vector, Vector, float]] = {}
    matrix = armature_object.matrix_world
    for bone_name in BONE_NAMES:
        bone = armature_object.data.bones.get(bone_name)
        if bone is None:
            continue
        head = matrix @ bone.head_local
        tail = matrix @ bone.tail_local
        length = max((tail - head).length, 0.02)
        segments[bone_name] = (head, tail, length)
    return segments


def chain_distance(
    point: Vector,
    segments: dict[str, tuple[Vector, Vector, float]],
    bone_names: list[str],
) -> float:
    distances = [
        point_to_segment_distance(point, segments[name][0], segments[name][1])
        for name in bone_names
        if name in segments
    ]
    return min(distances) if distances else float("inf")


def body_center_x(segments: dict[str, tuple[Vector, Vector, float]]) -> float:
    spine = segments.get("spine")
    if spine is not None:
        return (spine[0].x + spine[1].x) * 0.5
    xs = [point.x for head, tail, _length in segments.values() for point in (head, tail)]
    return sum(xs) / len(xs) if xs else 0.0


def rig_side_sign(segments: dict[str, tuple[Vector, Vector, float]]) -> float:
    pairs = [
        ("shoulder_right", "shoulder_left"),
        ("hip_right", "hip_left"),
        ("knee_right", "knee_left"),
        ("ankle_right", "ankle_left"),
    ]
    score = 0.0
    count = 0
    for right_name, left_name in pairs:
        if right_name in segments and left_name in segments:
            right_mid = (segments[right_name][0] + segments[right_name][1]) * 0.5
            left_mid = (segments[left_name][0] + segments[left_name][1]) * 0.5
            score += right_mid.x - left_mid.x
            count += 1
    if count == 0:
        return 1.0
    return 1.0 if score >= 0.0 else -1.0


def body_height_scale(segments: dict[str, tuple[Vector, Vector, float]]) -> float:
    zs = [point.z for head, tail, _length in segments.values() for point in (head, tail)]
    if not zs:
        return 1.0
    return max(max(zs) - min(zs), 0.5)


def hip_plane_z_at(
    point: Vector,
    segments: dict[str, tuple[Vector, Vector, float]],
) -> float | None:
    right = segments.get("hip_right")
    left = segments.get("hip_left")
    if right is None or left is None:
        spine = segments.get("spine")
        return spine[0].z if spine is not None else None

    right_point = right[1]
    left_point = left[1]
    span = left_point - right_point
    span_2d = Vector((span.x, span.y, 0.0))
    denom = span_2d.dot(span_2d)
    if denom <= 1e-8:
        return (right_point.z + left_point.z) * 0.5

    point_2d = Vector((point.x - right_point.x, point.y - right_point.y, 0.0))
    t = max(0.0, min(1.0, point_2d.dot(span_2d) / denom))
    return right_point.z + (left_point.z - right_point.z) * t


def signed_side_value(
    point: Vector,
    center_x: float,
    right_sign: float,
) -> float:
    return right_sign * (point.x - center_x)


def points_along_chain(
    point: Vector,
    segments: dict[str, tuple[Vector, Vector, float]],
    bone_names: list[str],
) -> dict[str, float]:
    result: dict[str, float] = {}
    for bone_name in bone_names:
        if bone_name not in segments:
            continue
        start, end, _length = segments[bone_name]
        projection, _segment_length = segment_axis_projection(point, start, end)
        result[bone_name] = projection
    return result


def candidate_bones_for_vertex(
    point: Vector,
    segments: dict[str, tuple[Vector, Vector, float]],
) -> list[str]:
    center_x = body_center_x(segments)
    right_sign = rig_side_sign(segments)
    height_scale = body_height_scale(segments)
    center_band = 0.06 * height_scale

    right_arm = ["upper_arm_right", "elbow_right", "wrist_right", "hand_right"]
    left_arm = ["upper_arm_left", "elbow_left", "wrist_left", "hand_left"]
    right_leg = ["knee_right", "ankle_right", "foot_right"]
    left_leg = ["knee_left", "ankle_left", "foot_left"]

    spine = segments.get("spine")
    hip_z = spine[0].z if spine is not None else point.z
    shoulder_z = spine[1].z if spine is not None else point.z
    upper_body_split = hip_z + 0.18 * max(shoulder_z - hip_z, 0.3)

    if abs(point.x - center_x) <= center_band:
        return ["spine"]

    side = "right" if signed_side_value(point, center_x, right_sign) > 0.0 else "left"
    arm_bones = right_arm if side == "right" else left_arm
    leg_bones = right_leg if side == "right" else left_leg
    torso_bones = ["spine"]

    arm_distance = chain_distance(point, segments, arm_bones)
    leg_distance = chain_distance(point, segments, leg_bones)
    torso_distance = chain_distance(point, segments, torso_bones)

    if point.z >= upper_body_split and arm_distance <= min(leg_distance * 0.95, torso_distance * 1.10):
        projections = points_along_chain(point, segments, arm_bones)
        upper_len = segments[arm_bones[0]][2] if arm_bones[0] in segments else 0.05
        elbow_len = segments[arm_bones[1]][2] if arm_bones[1] in segments else 0.05
        wrist_len = segments[arm_bones[2]][2] if arm_bones[2] in segments else 0.05

        if projections.get(arm_bones[2], -1.0) > 0.20 * wrist_len:
            return arm_bones[2:]
        if projections.get(arm_bones[1], -1.0) > 0.10 * elbow_len:
            return arm_bones[1:]
        if projections.get(arm_bones[0], -1.0) > 0.05 * upper_len:
            return arm_bones[:3]
        return arm_bones[:2]

    if leg_distance <= min(arm_distance * 0.95, torso_distance * 1.10):
        projections = points_along_chain(point, segments, leg_bones)
        hip_len = segments[leg_bones[0]][2] if leg_bones[0] in segments else 0.05
        knee_len = segments[leg_bones[1]][2] if leg_bones[1] in segments else 0.05
        ankle_len = segments[leg_bones[2]][2] if leg_bones[2] in segments else 0.05

        if projections.get(leg_bones[2], -1.0) > 0.12 * ankle_len:
            return leg_bones[2:]
        if projections.get(leg_bones[1], -1.0) > 0.08 * knee_len:
            return leg_bones[1:]
        if projections.get(leg_bones[0], -1.0) > 0.10 * hip_len:
            return leg_bones[:2]
        return [leg_bones[0], "spine"]

    if arm_distance < torso_distance * 0.70:
        return [f"upper_arm_{side}", f"elbow_{side}"]
    return torso_bones


def mesh_graph_adjacency(mesh_object: bpy.types.Object) -> list[list[tuple[int, float]]]:
    matrix = mesh_object.matrix_world
    vertices = mesh_object.data.vertices
    adjacency: list[dict[int, float]] = [dict() for _vertex in vertices]

    def add_edge(a: int, b: int) -> None:
        if a == b:
            return
        distance = (matrix @ vertices[a].co - matrix @ vertices[b].co).length
        if distance <= 1e-12:
            return
        previous = adjacency[a].get(b)
        if previous is None or distance < previous:
            adjacency[a][b] = distance
            adjacency[b][a] = distance

    for polygon in mesh_object.data.polygons:
        indices = list(polygon.vertices)
        if len(indices) < 2:
            continue
        for index, vertex_index in enumerate(indices):
            add_edge(vertex_index, indices[(index + 1) % len(indices)])

    return [list(neighbours.items()) for neighbours in adjacency]


def nearest_vertex_indices(mesh_object: bpy.types.Object, points: list[Vector]) -> list[int]:
    matrix = mesh_object.matrix_world
    world_vertices = [matrix @ vertex.co for vertex in mesh_object.data.vertices]
    result: list[int] = []
    for point in points:
        if not world_vertices:
            break
        result.append(
            min(
                range(len(world_vertices)),
                key=lambda index: (world_vertices[index] - point).length_squared,
            )
        )
    return sorted(set(result))


def multi_source_dijkstra(
    adjacency: list[list[tuple[int, float]]],
    sources: list[int],
) -> list[float]:
    distances = [float("inf")] * len(adjacency)
    queue: list[tuple[float, int]] = []
    for source in sources:
        if 0 <= source < len(distances) and distances[source] > 0.0:
            distances[source] = 0.0
            heapq.heappush(queue, (0.0, source))

    while queue:
        current_distance, vertex_index = heapq.heappop(queue)
        if current_distance != distances[vertex_index]:
            continue
        for neighbour, edge_length in adjacency[vertex_index]:
            candidate = current_distance + edge_length
            if candidate < distances[neighbour]:
                distances[neighbour] = candidate
                heapq.heappush(queue, (candidate, neighbour))
    return distances


def segment_sample_points(
    segments: dict[str, tuple[Vector, Vector, float]],
    bone_names: list[str],
) -> list[Vector]:
    points: list[Vector] = []
    for bone_name in bone_names:
        if bone_name not in segments:
            continue
        head, tail, _length = segments[bone_name]
        points.extend([head, (head + tail) * 0.5, tail])
    return points


def build_influence_regions(
    mesh_object: bpy.types.Object,
    segments: dict[str, tuple[Vector, Vector, float]],
) -> dict[str, list[float]]:
    adjacency = mesh_graph_adjacency(mesh_object)
    region_chains = {
        "right_arm": ["upper_arm_right", "elbow_right", "wrist_right", "hand_right"],
        "left_arm": ["upper_arm_left", "elbow_left", "wrist_left", "hand_left"],
        "right_leg": ["knee_right", "ankle_right", "foot_right"],
        "left_leg": ["knee_left", "ankle_left", "foot_left"],
        "torso": ["spine", "shoulder_right", "shoulder_left"],
    }
    distances: dict[str, list[float]] = {}
    for region, chain in region_chains.items():
        sources = nearest_vertex_indices(mesh_object, segment_sample_points(segments, chain))
        distances[region] = multi_source_dijkstra(adjacency, sources)
    return distances


def preferred_influence_region(
    point: Vector,
    vertex_index: int,
    region_distances: dict[str, list[float]],
    segments: dict[str, tuple[Vector, Vector, float]],
    topcodes: dict[int, Vector] | None = None,
) -> str:
    center_x = body_center_x(segments)
    right_sign = rig_side_sign(segments)
    height_scale = body_height_scale(segments)
    center_band = 0.035 * height_scale

    spine = segments.get("spine")
    hip_z = spine[0].z if spine is not None else point.z
    shoulder_z = spine[1].z if spine is not None else point.z
    torso_top = shoulder_z + 0.08 * height_scale
    upper_body_split = hip_z + 0.16 * max(shoulder_z - hip_z, 0.3)
    hip_plane_z = hip_plane_z_at(point, segments)
    hip_plane_margin = max(0.006, 0.004 * height_scale)

    if point.z > torso_top:
        return "torso"

    side = "right" if signed_side_value(point, center_x, right_sign) > 0.0 else "left"
    side_arm = f"{side}_arm"
    side_leg = f"{side}_leg"
    right_leg_distance = region_distances["right_leg"][vertex_index]
    left_leg_distance = region_distances["left_leg"][vertex_index]
    torso_distance = region_distances["torso"][vertex_index]
    arm_distance = region_distances[side_arm][vertex_index]
    leg_distance = region_distances[side_leg][vertex_index]

    if hip_plane_z is not None and point.z <= hip_plane_z - hip_plane_margin:
        if abs(point.x - center_x) <= center_band:
            return "right_leg" if right_leg_distance <= left_leg_distance else "left_leg"
        return side_leg

    if hip_plane_z is not None and point.z >= hip_plane_z + hip_plane_margin and point.z < upper_body_split:
        return "torso"

    if abs(point.x - center_x) <= center_band:
        if point.z < upper_body_split:
            return "right_leg" if right_leg_distance <= left_leg_distance else "left_leg"
        return "torso"

    if point.z >= upper_body_split:
        upper_name = f"upper_arm_{side}"
        side_sign = 1.0 if side == "right" else -1.0
        arm_laterals = [
            side_sign * signed_side_value(point_on_bone, center_x, right_sign)
            for bone_name in (upper_name, f"elbow_{side}", f"wrist_{side}", f"hand_{side}")
            if bone_name in segments
            for point_on_bone in (segments[bone_name][0], segments[bone_name][1])
        ]
        arm_lateral = max([value for value in arm_laterals if value > 0.0], default=0.06 * height_scale)
        point_lateral = side_sign * signed_side_value(point, center_x, right_sign)
        is_lateral_arm_surface = point_lateral > max(0.08 * height_scale, 0.35 * arm_lateral)
        if arm_ownership_corridor(point, side, segments, topcodes):
            return side_arm
        if (
            is_lateral_arm_surface
            and arm_distance < torso_distance * 0.78
            and arm_distance < 0.16 * height_scale
        ):
            return side_arm
        return "torso"

    if leg_distance < torso_distance * 1.45:
        return side_leg
    return "torso"


def allowed_bones_for_region(region: str) -> set[str]:
    return {
        "right_arm": {
            "upper_arm_right",
            "elbow_right",
            "wrist_right",
            "hand_right",
        },
        "left_arm": {
            "upper_arm_left",
            "elbow_left",
            "wrist_left",
            "hand_left",
        },
        "right_leg": {"knee_right", "ankle_right", "foot_right"},
        "left_leg": {"knee_left", "ankle_left", "foot_left"},
        "torso": {
            "spine",
        },
    }[region]


def fallback_region_weights(
    point: Vector,
    allowed_bones: set[str],
    segments: dict[str, tuple[Vector, Vector, float]],
) -> list[tuple[str, float]]:
    scored: list[tuple[str, float]] = []
    for bone_name in allowed_bones:
        if bone_name not in segments:
            continue
        head, tail, length = segments[bone_name]
        distance = point_to_segment_distance(point, head, tail)
        radius = max(0.04, length * 0.65)
        scored.append((bone_name, math.exp(-((distance / radius) ** 2))))
    scored.sort(key=lambda item: item[1], reverse=True)
    top = scored[:4]
    total = sum(weight for _bone_name, weight in top)
    if total <= 1e-8:
        return [("spine", 1.0)] if "spine" in allowed_bones else []
    return [(bone_name, weight / total) for bone_name, weight in top]


def filter_terminal_weights(
    point: Vector,
    weights: list[tuple[str, float]],
    segments: dict[str, tuple[Vector, Vector, float]],
) -> list[tuple[str, float]]:
    if not weights:
        return weights

    height_scale = body_height_scale(segments)
    filtered: list[tuple[str, float]] = []
    for bone_name, weight in weights:
        if bone_name.startswith("hand_"):
            if bone_name not in segments:
                continue
            head, tail, length = segments[bone_name]
            hand_radius = max(0.065, length * 3.0, 0.04 * height_scale)
            if point_to_segment_distance(point, head, tail) > hand_radius:
                continue
        if bone_name.startswith(("elbow_", "wrist_")):
            if bone_name not in segments:
                continue
            head, tail, length = segments[bone_name]
            projection, segment_length = segment_axis_projection(point, head, tail)
            arm_radius = max(0.065, 0.045 * height_scale)
            if point_to_segment_distance(point, head, tail) > arm_radius:
                continue
            if bone_name.startswith("elbow_") and not (-0.12 * segment_length <= projection <= 1.08 * segment_length):
                continue
            if bone_name.startswith("wrist_") and not (-0.10 * segment_length <= projection <= 0.98 * segment_length):
                continue
        if bone_name.startswith("ankle_"):
            if bone_name not in segments:
                continue
            head, tail, length = segments[bone_name]
            projection, segment_length = segment_axis_projection(point, head, tail)
            if not (0.18 * segment_length <= projection <= 1.05 * segment_length):
                continue
            shin_radius = max(0.065, 0.045 * height_scale)
            if point_to_segment_distance(point, head, tail) > shin_radius:
                continue
        if bone_name.startswith("foot_"):
            if bone_name not in segments:
                continue
            head, _tail, _length = segments[bone_name]
            if point.z > head.z + 0.01:
                continue
        filtered.append((bone_name, weight))
    return filtered


def point_in_segment_corridor(
    point: Vector,
    start: Vector,
    end: Vector,
    half_width: float,
    start_pad: float = 0.0,
    end_pad: float = 0.0,
) -> bool:
    projection, length = segment_axis_projection(point, start, end)
    if length <= 1e-8:
        return False
    if projection < -start_pad * length or projection > (1.0 + end_pad) * length:
        return False
    axis = end - start
    axis.normalize()
    lateral = (point - start - axis * projection).length
    return lateral <= half_width


def armpit_plane_allows_arm(
    point: Vector,
    side: str,
    topcodes: dict[int, Vector] | None,
    segments: dict[str, tuple[Vector, Vector, float]],
) -> bool:
    if topcodes is None:
        return True

    if side == "right":
        required = (61, 87, 91)
        upper_name = "upper_arm_right"
    else:
        required = (79, 93, 103)
        upper_name = "upper_arm_left"
    if any(code not in topcodes for code in required) or upper_name not in segments:
        return True

    shoulder = topcodes[required[0]]
    fold_front = topcodes[required[1]]
    fold_back = topcodes[required[2]]
    fold_axis = fold_back - fold_front
    shoulder_axis = shoulder - fold_front
    normal = fold_axis.cross(shoulder_axis)
    if normal.length <= 1e-8:
        return True
    normal.normalize()

    plane_center = (shoulder + fold_front + fold_back) / 3.0
    upper_tail = segments[upper_name][1]
    if (upper_tail - plane_center).dot(normal) < 0.0:
        normal.negate()

    height_scale = body_height_scale(segments)
    # Tiny tolerance keeps the fold itself from being split by numerical noise.
    return (point - plane_center).dot(normal) >= -max(0.010, 0.006 * height_scale)


def arm_ownership_corridor(
    point: Vector,
    side: str,
    segments: dict[str, tuple[Vector, Vector, float]],
    topcodes: dict[int, Vector] | None = None,
) -> bool:
    center_x = body_center_x(segments)
    right_sign = rig_side_sign(segments)
    height_scale = body_height_scale(segments)
    side_factor = 1.0 if side == "right" else -1.0
    lateral = side_factor * signed_side_value(point, center_x, right_sign)
    if lateral < max(0.035, 0.020 * height_scale):
        return False
    if not armpit_plane_allows_arm(point, side, topcodes, segments):
        return False

    upper_name = f"upper_arm_{side}"
    elbow_name = f"elbow_{side}"
    wrist_name = f"wrist_{side}"
    if any(name not in segments for name in (upper_name, elbow_name, wrist_name)):
        return False

    upper_head, upper_tail, _upper_length = segments[upper_name]
    elbow_head, elbow_tail, _elbow_length = segments[elbow_name]
    wrist_head, wrist_tail, _wrist_length = segments[wrist_name]
    shoulder_width = max(0.115, 0.065 * height_scale)
    arm_width = max(0.105, 0.060 * height_scale)
    forearm_width = max(0.095, 0.052 * height_scale)

    # The first two corridors overlap deliberately. This keeps armpit-side
    # upper-arm vertices in the arm while still rejecting torso patches that
    # are only graph-connected to the arm through a scan bridge.
    checks = [
        (upper_name, upper_head, upper_tail, shoulder_width, 0.10, 0.60),
        (elbow_name, elbow_head, elbow_tail, arm_width, 0.28, 0.08),
        (wrist_name, wrist_head, wrist_tail, forearm_width, 0.06, 0.04),
    ]
    for _bone_name, start, end, half_width, start_pad, end_pad in checks:
        if point_in_segment_corridor(point, start, end, half_width, start_pad, end_pad):
            return True
    return False


def limb_subdivision_weights(
    point: Vector,
    region: str,
    segments: dict[str, tuple[Vector, Vector, float]],
) -> list[tuple[str, float]] | None:
    height_scale = body_height_scale(segments)
    if region in ("right_arm", "left_arm"):
        side = "right" if region == "right_arm" else "left"
        names = [f"upper_arm_{side}", f"elbow_{side}", f"wrist_{side}", f"hand_{side}"]
        if any(name not in segments for name in names):
            return None
        upper_name, elbow_name, wrist_name, hand_name = names
        upper_head, upper_tail, _upper_length = segments[upper_name]
        elbow_head, elbow_tail, _elbow_length = segments[elbow_name]
        wrist_head, wrist_tail, _wrist_length = segments[wrist_name]
        hand_head, hand_mid, _hand_length = segments[hand_name]
        hand_tip = hand_head + (hand_mid - hand_head) * 2.0
        arm_width = max(0.09, 0.055 * height_scale)
        hand_width = 0.09
        chain = [
            (upper_name, upper_head, upper_tail, arm_width, 0.04, 0.04),
            (elbow_name, elbow_head, elbow_tail, arm_width, 0.04, 0.04),
            (wrist_name, wrist_head, wrist_tail, arm_width, 0.04, 0.00),
            (hand_name, hand_head, hand_tip, hand_width, 0.00, 0.15),
        ]
        for bone_name, start, end, half_width, start_pad, end_pad in chain:
            if point_in_segment_corridor(point, start, end, half_width, start_pad, end_pad):
                return [(bone_name, 1.0)]
        return [("spine", 1.0)]

    if region in ("right_leg", "left_leg"):
        side = "right" if region == "right_leg" else "left"
        knee_name = f"knee_{side}"
        ankle_name = f"ankle_{side}"
        foot_name = f"foot_{side}"
        if any(name not in segments for name in (knee_name, ankle_name, foot_name)):
            return None
        knee_head, knee_tail, _knee_length = segments[knee_name]
        ankle_head, ankle_tail, _ankle_length = segments[ankle_name]
        foot_head, _foot_tail, _foot_length = segments[foot_name]

        front_axis = Vector((0.0, -1.0, 0.0))
        side_axis = Vector((1.0, 0.0, 0.0))
        relative_foot = point - foot_head
        foot_forward = relative_foot.dot(front_axis)
        foot_side = abs(relative_foot.dot(side_axis))
        toe_length = max(0.24, 0.15 * height_scale)
        heel_allowance = max(0.16, 0.10 * height_scale)
        foot_half_width = max(0.12, 0.07 * height_scale)
        if (
            -heel_allowance <= foot_forward <= toe_length
            and foot_side <= foot_half_width
            and point.z <= ankle_tail.z + 0.01
        ):
            return [(foot_name, 1.0)]

        shin_width = max(0.10, 0.065 * height_scale)
        thigh_width = max(0.12, 0.08 * height_scale)
        if point_in_segment_corridor(point, ankle_head, ankle_tail, shin_width, 0.00, 0.03):
            return [(ankle_name, 1.0)]
        if point_in_segment_corridor(point, knee_head, knee_tail, thigh_width, 0.02, 0.02):
            return [(knee_name, 1.0)]
        return [("spine", 1.0)]

    return None


def hip_root_transition_weights(
    point: Vector,
    region: str,
    segments: dict[str, tuple[Vector, Vector, float]],
) -> list[tuple[str, float]] | None:
    if region not in ("right_leg", "left_leg"):
        return None

    side = "right" if region == "right_leg" else "left"
    knee_name = f"knee_{side}"
    if "spine" not in segments or knee_name not in segments:
        return None

    center_x = body_center_x(segments)
    right_sign = rig_side_sign(segments)
    sign = 1.0 if side == "right" else -1.0
    height_scale = body_height_scale(segments)
    spine_head, spine_tail, _spine_length = segments["spine"]
    hip_z = spine_head.z
    lateral = sign * signed_side_value(point, center_x, right_sign)

    knee_head, knee_tail, _knee_length = segments[knee_name]
    knee_lateral = max(
        sign * signed_side_value(knee_head, center_x, right_sign),
        sign * signed_side_value(knee_tail, center_x, right_sign),
    )
    leg_lateral = max(knee_lateral, 0.03 * height_scale)

    # Keep the narrow crotch seam on the torso, but let the side thigh root
    # blend into hip/knee. This follows the stronger leg behavior from the
    # alternate skeleton script without copying its full weighting system.
    if lateral < max(0.012 * height_scale, 0.15 * leg_lateral):
        return None

    z_top = hip_z + 0.05 * height_scale
    z_bottom = hip_z - 0.22 * height_scale
    if point.z > z_top or point.z < z_bottom:
        return None

    if abs(point.y - knee_head.y) > 0.14 * height_scale:
        return None

    d_spine = point_to_segment_distance(point, spine_head, spine_tail)
    d_knee = point_to_segment_distance(point, knee_head, knee_tail)
    if d_knee > 0.45 * height_scale:
        return None

    z_alpha = max(0.0, min(1.0, (z_top - point.z) / max(z_top - z_bottom, 1e-6)))
    lateral_inner = max(0.0, 0.10 * leg_lateral)
    lateral_span = max(0.05 * height_scale, leg_lateral - lateral_inner)
    lateral_alpha = max(0.0, min(1.0, (lateral - lateral_inner) / lateral_span))

    spine_cap = 0.10 * max(0.0, 1.0 - lateral_alpha) * max(0.0, 0.50 - z_alpha) / 0.50
    spine_cap = max(0.0, min(0.10, spine_cap))

    knee_bias = (1.00 + 0.55 * z_alpha) / max(d_knee, 1e-5)

    weights = [
        ("spine", spine_cap),
        (knee_name, 1.0 - spine_cap),
    ]
    total = sum(weight for _bone_name, weight in weights)
    if total <= 1e-8:
        return None
    return [(bone_name, weight / total) for bone_name, weight in weights if weight > 1e-5]


def distal_leg_override_weights(
    point: Vector,
    region: str,
    segments: dict[str, tuple[Vector, Vector, float]],
) -> list[tuple[str, float]] | None:
    if region not in ("right_leg", "left_leg"):
        return None

    side = "right" if region == "right_leg" else "left"
    ankle_name = f"ankle_{side}"
    foot_name = f"foot_{side}"
    knee_name = f"knee_{side}"
    if ankle_name not in segments or foot_name not in segments or knee_name not in segments:
        return None

    height_scale = body_height_scale(segments)
    knee_head, knee_tail, _knee_length = segments[knee_name]
    ankle_head, ankle_tail, ankle_length = segments[ankle_name]
    foot_head, foot_tail, foot_length = segments[foot_name]

    d_ankle = point_to_segment_distance(point, ankle_head, ankle_tail)
    d_knee = point_to_segment_distance(point, knee_head, knee_tail)
    ankle_projection, ankle_segment_length = segment_axis_projection(point, ankle_head, ankle_tail)

    ankle_radius = max(0.055, ankle_length * 1.7, 0.035 * height_scale)
    ankle_z = ankle_tail.z
    front_axis = Vector((0.0, -1.0, 0.0))
    side_axis = Vector((1.0, 0.0, 0.0))
    foot_origin = foot_head
    relative_foot = point - foot_origin
    foot_forward = relative_foot.dot(front_axis)
    foot_side = abs(relative_foot.dot(side_axis))
    toe_length = max(0.24, 0.15 * height_scale)
    heel_allowance = max(0.16, 0.10 * height_scale)
    foot_half_width = max(0.12, 0.07 * height_scale)
    # Foot surfaces use a local front-facing box from ankle to toe. A radius
    # around the foot bone is too unstable on scans with shoes or flat artifacts.
    if (
        -heel_allowance <= foot_forward <= toe_length
        and foot_side <= foot_half_width
        and point.z <= ankle_z + 0.01
    ):
        return [(foot_name, 0.88), (ankle_name, 0.12)]

    # Lower shin/ankle vertices follow the ankle, with knee only as a hinge
    # support. Keep this region away from hip ownership.
    if (
        d_ankle <= ankle_radius
        and 0.18 * ankle_segment_length <= ankle_projection <= 1.05 * ankle_segment_length
        and d_ankle <= d_knee * 1.15
    ):
        return [(ankle_name, 0.82), (knee_name, 0.18)]

    return None


def terminal_hand_weights(
    point: Vector,
    side: str,
    segments: dict[str, tuple[Vector, Vector, float]],
) -> list[tuple[str, float]] | None:
    hand_name = f"hand_{side}"
    wrist_name = f"wrist_{side}"
    if hand_name not in segments or wrist_name not in segments:
        return None

    center_x = body_center_x(segments)
    right_sign = rig_side_sign(segments)
    side_factor = 1.0 if side == "right" else -1.0
    if side_factor * signed_side_value(point, center_x, right_sign) < -0.03:
        return None

    hand_start, hand_midpoint, _hand_bone_length = segments[hand_name]
    wrist_start, wrist_end, wrist_length = segments[wrist_name]
    hand_tip = hand_start + (hand_midpoint - hand_start) * 2.0
    hand_axis = hand_tip - hand_start
    hand_length = hand_axis.length
    if hand_length <= 1e-8:
        return None
    hand_axis.normalize()

    wrist_axis = hand_start - wrist_start
    if wrist_axis.length > 1e-8:
        wrist_axis.normalize()
    else:
        wrist_axis = hand_axis.copy()

    height_scale = body_height_scale(segments)
    up_hint = Vector((0.0, 0.0, 1.0))
    if abs(hand_axis.dot(up_hint)) > 0.90:
        up_hint = Vector((0.0, 1.0, 0.0))
    side_axis = hand_axis.cross(up_hint)
    if side_axis.length <= 1e-8:
        side_axis = Vector((1.0, 0.0, 0.0))
    side_axis.normalize()
    height_axis = side_axis.cross(hand_axis)
    if height_axis.length <= 1e-8:
        height_axis = Vector((0.0, 0.0, 1.0))
    height_axis.normalize()

    relative = point - hand_start
    along_hand = relative.dot(hand_axis)
    past_wrist = (point - hand_start).dot(wrist_axis)
    box_side = abs(relative.dot(side_axis))
    box_height = abs(relative.dot(height_axis))
    box_half_width = max(0.105, 0.055 * height_scale)
    in_hand_range = (
        along_hand >= -0.05 * hand_length
        and along_hand <= 1.28 * hand_length
        and past_wrist >= -0.03 * max(wrist_length, hand_length)
        and box_side <= box_half_width
        and box_height <= box_half_width
    )
    if not in_hand_range:
        return None
    if along_hand < 0.08 * hand_length:
        return [(hand_name, 0.75), (wrist_name, 0.25)]
    return [(hand_name, 1.0)]


def terminal_foot_weights(
    point: Vector,
    side: str,
    segments: dict[str, tuple[Vector, Vector, float]],
) -> list[tuple[str, float]] | None:
    ankle_name = f"ankle_{side}"
    foot_name = f"foot_{side}"
    if ankle_name not in segments or foot_name not in segments:
        return None

    height_scale = body_height_scale(segments)
    ankle_head, ankle_tail, _ankle_length = segments[ankle_name]
    foot_head, _foot_tail, _foot_length = segments[foot_name]
    front_axis = Vector((0.0, -1.0, 0.0))
    side_axis = Vector((1.0, 0.0, 0.0))
    relative = point - foot_head
    forward = relative.dot(front_axis)
    lateral = abs(relative.dot(side_axis))
    toe_length = max(0.24, 0.15 * height_scale)
    heel_allowance = max(0.16, 0.10 * height_scale)
    half_width = max(0.12, 0.07 * height_scale)

    # Foot ownership is height-gated by the ankle. This prevents ankle/foot
    # groups from climbing into the shin or knee on scans with shoes/artifacts.
    if point.z > ankle_tail.z + 0.015:
        return None
    if -heel_allowance <= forward <= toe_length and lateral <= half_width:
        return [(foot_name, 1.0)]
    if point_to_segment_distance(point, ankle_head, ankle_tail) <= max(0.07, 0.04 * height_scale):
        return [(ankle_name, 1.0)]
    return None


def deterministic_arm_weights(
    point: Vector,
    side: str,
    segments: dict[str, tuple[Vector, Vector, float]],
    weight_style: str,
) -> list[tuple[str, float]]:
    hand = terminal_hand_weights(point, side, segments)
    if hand:
        return hand

    chain = [f"upper_arm_{side}", f"elbow_{side}", f"wrist_{side}"]
    available = [name for name in chain if name in segments]
    if not available:
        return [("spine", 1.0)]

    best_name = min(
        available,
        key=lambda name: point_to_segment_distance(point, segments[name][0], segments[name][1]),
    )
    if weight_style == "doll":
        return [(best_name, 1.0)]

    head, tail, length = segments[best_name]
    projection, segment_length = segment_axis_projection(point, head, tail)
    joint_band = max(0.02, 0.08 * length)
    best_index = chain.index(best_name)
    if 0.0 <= projection <= joint_band and best_index > 0:
        previous_name = chain[best_index - 1]
        alpha = projection / max(joint_band, 1e-6)
        return [(previous_name, 1.0 - alpha), (best_name, alpha)]
    if segment_length - joint_band <= projection <= segment_length and best_index < len(chain) - 1:
        next_name = chain[best_index + 1]
        alpha = (projection - (segment_length - joint_band)) / max(joint_band, 1e-6)
        return [(best_name, 1.0 - alpha), (next_name, alpha)]
    return [(best_name, 1.0)]


def deterministic_leg_weights(
    point: Vector,
    side: str,
    segments: dict[str, tuple[Vector, Vector, float]],
    weight_style: str,
) -> list[tuple[str, float]]:
    foot = terminal_foot_weights(point, side, segments)
    if foot:
        return foot

    knee_name = f"knee_{side}"
    ankle_name = f"ankle_{side}"
    if knee_name not in segments or ankle_name not in segments:
        return [("spine", 1.0)]

    knee_head, knee_tail, _knee_length = segments[knee_name]
    ankle_head, ankle_tail, _ankle_length = segments[ankle_name]
    knee_z = knee_tail.z
    ankle_z = ankle_tail.z

    # Knee bone represents the thigh (hip -> knee). Ankle bone represents the
    # shin (knee -> ankle), so shin vertices should belong to ankle as soon as
    # they are below knee height, not only in the lower half of the lower leg.
    if point.z <= knee_z:
        owner = ankle_name
    else:
        owner = knee_name

    if weight_style == "doll":
        return [(owner, 1.0)]

    joint_band = max(0.025, 0.08 * abs(knee_z - ankle_z))
    if abs(point.z - knee_z) <= joint_band:
        alpha = max(0.0, min(1.0, (knee_z - point.z + joint_band) / (2.0 * joint_band)))
        return [(knee_name, 1.0 - alpha), (ankle_name, alpha)]
    if abs(point.z - ankle_z) <= joint_band:
        alpha = max(0.0, min(1.0, (ankle_z - point.z + joint_band) / (2.0 * joint_band)))
        return [(ankle_name, 1.0 - alpha), (f"foot_{side}", alpha)]
    return [(owner, 1.0)]


def deterministic_vertex_weights(
    point: Vector,
    vertex_index: int,
    region_distances: dict[str, list[float]],
    segments: dict[str, tuple[Vector, Vector, float]],
    weight_style: str,
    topcodes: dict[int, Vector] | None = None,
) -> tuple[str, list[tuple[str, float]]]:
    for side in ("right", "left"):
        hand = terminal_hand_weights(point, side, segments)
        if hand:
            return f"{side}_arm", hand

    region = preferred_influence_region(point, vertex_index, region_distances, segments, topcodes)
    if region in ("right_arm", "left_arm"):
        side = "right" if region == "right_arm" else "left"
        if not arm_ownership_corridor(point, side, segments, topcodes):
            weights = [("spine", 1.0)]
            region = "torso"
        else:
            weights = deterministic_arm_weights(point, side, segments, weight_style)
    elif region in ("right_leg", "left_leg"):
        side = "right" if region == "right_leg" else "left"
        weights = deterministic_leg_weights(point, side, segments, weight_style)
        transition = hip_root_transition_weights(point, region, segments)
        if transition and weights and weights[0][0].startswith("knee_") and weight_style != "doll":
            weights = transition
    else:
        weights = [("spine", 1.0)]

    filtered = [
        (bone_name, weight)
        for bone_name, weight in weights
        if bone_name in BONE_NAMES and bone_name in segments and weight > 1e-5
    ]
    if not filtered:
        filtered = [("spine", 1.0)]
    total = sum(weight for _bone_name, weight in filtered)
    normalized = [(bone_name, weight / total) for bone_name, weight in filtered] if total > 1e-8 else [("spine", 1.0)]
    return region, normalized


def cleanup_weights_with_influence_masks(
    mesh_object: bpy.types.Object,
    armature_object: bpy.types.Object,
    weight_style: str,
) -> None:
    segments = deform_bone_segments(armature_object)
    region_distances = build_influence_regions(mesh_object, segments)
    group_map = {
        bone_name: mesh_object.vertex_groups.get(bone_name)
        for bone_name in BONE_NAMES
        if mesh_object.vertex_groups.get(bone_name) is not None
    }
    if not group_map:
        return

    for vertex in mesh_object.data.vertices:
        point = mesh_object.matrix_world @ vertex.co
        region = preferred_influence_region(point, vertex.index, region_distances, segments)
        allowed = allowed_bones_for_region(region)
        current: list[tuple[str, float]] = []
        subdivision = limb_subdivision_weights(point, region, segments)
        hip_transition = hip_root_transition_weights(point, region, segments)
        distal_leg = distal_leg_override_weights(point, region, segments)
        for group_ref in vertex.groups:
            group = mesh_object.vertex_groups[group_ref.group]
            if group.name in allowed and group.name in group_map and group_ref.weight > 1e-5:
                current.append((group.name, group_ref.weight))

        if subdivision:
            current = subdivision
        elif distal_leg:
            current = distal_leg
        elif hip_transition:
            current = hip_transition
        elif not current:
            current = fallback_region_weights(point, allowed, segments)
        current = filter_terminal_weights(point, current, segments)
        if not current:
            current = fallback_region_weights(
                point,
                {bone_name for bone_name in allowed if not bone_name.startswith("hand_")},
                segments,
            )
            current = filter_terminal_weights(point, current, segments)
        if not current:
            fallback_bone = "spine"
            if region in ("right_leg", "left_leg"):
                fallback_bone = f"knee_{'right' if region == 'right_leg' else 'left'}"
            current = [(fallback_bone, 1.0)] if fallback_bone in segments else []

        if weight_style == "doll" and current and not subdivision and not hip_transition and not distal_leg:
            current = [max(current, key=lambda item: item[1])]

        total = sum(weight for _bone_name, weight in current)
        normalized = (
            [(bone_name, weight / total) for bone_name, weight in current if total > 1e-8]
            if total > 1e-8
            else []
        )

        for group in group_map.values():
            try:
                group.remove([vertex.index])
            except RuntimeError:
                pass
        for bone_name, weight in normalized:
            if bone_name in group_map:
                group_map[bone_name].add([vertex.index], weight, "REPLACE")


def weight_stats(mesh_object: bpy.types.Object) -> tuple[int, int, float]:
    deform_group_names = {group.name for group in mesh_object.vertex_groups if group.name in BONE_NAMES}
    weighted_vertices = 0
    total_influences = 0
    for vertex in mesh_object.data.vertices:
        influences = [
            group.weight
            for group in vertex.groups
            if mesh_object.vertex_groups[group.group].name in deform_group_names and group.weight > 1e-5
        ]
        if influences:
            weighted_vertices += 1
            total_influences += len(influences)
    total_vertices = len(mesh_object.data.vertices)
    avg_influences = (total_influences / weighted_vertices) if weighted_vertices else 0.0
    return weighted_vertices, total_vertices, avg_influences


def validation_warnings(
    mesh_object: bpy.types.Object,
    armature_object: bpy.types.Object,
    topcodes: dict[int, Vector],
) -> list[str]:
    warnings: list[str] = []
    weighted_vertices, total_vertices, _avg_influences = weight_stats(mesh_object)
    unweighted_vertices = total_vertices - weighted_vertices
    if unweighted_vertices:
        warnings.append(f"unweighted_vertices={unweighted_vertices}")

    segments = deform_bone_segments(armature_object)
    center_x = body_center_x(segments)
    right_sign = detect_side_sign(topcodes)
    height_scale = body_height_scale(segments)
    lateral_margin = max(0.010, 0.008 * height_scale)

    for side, side_factor in (("right", 1.0), ("left", -1.0)):
        shoulder = segments.get(f"shoulder_{side}")
        upper = segments.get(f"upper_arm_{side}")
        elbow = segments.get(f"elbow_{side}")
        wrist = segments.get(f"wrist_{side}")
        if upper is not None:
            upper_head_lateral = side_factor * signed_side_value(upper[0], center_x, right_sign)
            upper_tail_lateral = side_factor * signed_side_value(upper[1], center_x, right_sign)
            if upper_tail_lateral + lateral_margin < upper_head_lateral:
                warnings.append(f"{side}_upper_arm_points_inward")
        if shoulder is not None and upper is not None and elbow is not None:
            upper_length = (upper[1] - upper[0]).length
            elbow_length = (elbow[1] - elbow[0]).length
            if upper_length < max(0.025, 0.018 * height_scale):
                warnings.append(f"{side}_upper_arm_too_short")
            if elbow_length < max(0.025, 0.018 * height_scale):
                warnings.append(f"{side}_elbow_too_short")
        if elbow is not None and wrist is not None:
            wrist_length = (wrist[1] - wrist[0]).length
            if wrist_length < max(0.025, 0.018 * height_scale):
                warnings.append(f"{side}_wrist_too_short")

    for side in ("right", "left"):
        knee = segments.get(f"knee_{side}")
        ankle = segments.get(f"ankle_{side}")
        if knee is not None and knee[1].z > knee[0].z + max(0.010, 0.006 * height_scale):
            warnings.append(f"{side}_knee_points_up")
        if ankle is not None and ankle[1].z > ankle[0].z + max(0.010, 0.006 * height_scale):
            warnings.append(f"{side}_ankle_points_up")

    return warnings


def assign_distance_weights(mesh_object: bpy.types.Object, armature_object: bpy.types.Object) -> str:
    segments = deform_bone_segments(armature_object)
    group_map = {}
    for bone_name in BONE_NAMES:
        group = mesh_object.vertex_groups.get(bone_name)
        if group is None:
            group = mesh_object.vertex_groups.new(name=bone_name)
        else:
            group.remove(list(range(len(mesh_object.data.vertices))))
        group_map[bone_name] = group

    for vertex in mesh_object.data.vertices:
        point = mesh_object.matrix_world @ vertex.co
        candidate_bones = candidate_bones_for_vertex(point, segments)
        scored: list[tuple[str, float]] = []
        for bone_name in candidate_bones:
            if bone_name not in segments:
                continue
            head, tail, length = segments[bone_name]
            distance = point_to_segment_distance(point, head, tail)
            radius = max(0.04, length * 0.6)
            weight = math.exp(-((distance / radius) ** 2))
            weight *= weight_multiplier_for_bone(bone_name, point, head, tail)
            if weight > 1e-4:
                scored.append((bone_name, weight))

        if not scored:
            nearest_bone = min(
                (
                    (bone_name, segments[bone_name])
                    for bone_name in candidate_bones
                    if bone_name in segments
                ),
                key=lambda item: point_to_segment_distance(point, item[1][0], item[1][1]),
            )[0]
            group_map[nearest_bone].add([vertex.index], 1.0, "REPLACE")
            continue

        scored.sort(key=lambda item: item[1], reverse=True)
        top = scored[:4]
        total = sum(weight for _, weight in top)
        if total <= 1e-8:
            nearest_bone = top[0][0]
            group_map[nearest_bone].add([vertex.index], 1.0, "REPLACE")
            continue

        for bone_name, weight in top:
            group_map[bone_name].add([vertex.index], weight / total, "REPLACE")

    modifier = mesh_object.modifiers.get("Armature")
    if modifier is None:
        modifier = mesh_object.modifiers.new(name="Armature", type="ARMATURE")
    modifier.object = armature_object
    mesh_object.parent = armature_object
    return "distance_fallback"


def assign_deterministic_weights(
    mesh_object: bpy.types.Object,
    armature_object: bpy.types.Object,
    weight_style: str,
    topcodes: dict[int, Vector],
) -> str:
    segments = deform_bone_segments(armature_object)
    region_distances = build_influence_regions(mesh_object, segments)
    group_map = {}
    all_vertex_indices = list(range(len(mesh_object.data.vertices)))
    for bone_name in BONE_NAMES:
        group = mesh_object.vertex_groups.get(bone_name)
        if group is None:
            group = mesh_object.vertex_groups.new(name=bone_name)
        else:
            group.remove(all_vertex_indices)
        group_map[bone_name] = group

    for vertex in mesh_object.data.vertices:
        point = mesh_object.matrix_world @ vertex.co
        _region, weights = deterministic_vertex_weights(
            point,
            vertex.index,
            region_distances,
            segments,
            weight_style,
            topcodes,
        )
        for bone_name, weight in weights:
            group_map[bone_name].add([vertex.index], weight, "REPLACE")

    modifier = mesh_object.modifiers.get("Armature")
    if modifier is None:
        modifier = mesh_object.modifiers.new(name="Armature", type="ARMATURE")
    modifier.object = armature_object
    mesh_object.parent = armature_object
    method_name = f"deterministic_{weight_style}_body_part_weights"
    return method_name


def rebalance_hand_weights(mesh_object: bpy.types.Object, armature_object: bpy.types.Object) -> None:
    segments = deform_bone_segments(armature_object)
    center_x = body_center_x(segments)
    right_sign = rig_side_sign(segments)
    group_map = {
        bone_name: mesh_object.vertex_groups.get(bone_name)
        for bone_name in BONE_NAMES
        if mesh_object.vertex_groups.get(bone_name) is not None
    }
    for side in ("right", "left"):
        hand_name = f"hand_{side}"
        wrist_name = f"wrist_{side}"
        elbow_name = f"elbow_{side}"
        side_sign = 1.0 if side == "right" else -1.0
        if hand_name not in segments or wrist_name not in segments:
            continue

        hand_group = mesh_object.vertex_groups.get(hand_name)
        wrist_group = mesh_object.vertex_groups.get(wrist_name)
        elbow_group = mesh_object.vertex_groups.get(elbow_name)
        if hand_group is None or wrist_group is None:
            continue

        hand_start, hand_midpoint, _hand_bone_length = segments[hand_name]
        wrist_start, wrist_end, wrist_length = segments[wrist_name]
        hand_tip = hand_start + (hand_midpoint - hand_start) * 2.0
        hand_axis = hand_tip - hand_start
        hand_length = hand_axis.length
        if hand_axis.length <= 1e-12:
            continue
        hand_axis.normalize()
        wrist_axis = hand_start - wrist_start
        if wrist_axis.length > 1e-12:
            wrist_axis.normalize()
        else:
            wrist_axis = hand_axis.copy()
        box_half_width = 0.09

        for vertex in mesh_object.data.vertices:
            point = mesh_object.matrix_world @ vertex.co
            if side_sign * signed_side_value(point, center_x, right_sign) < -0.02:
                continue
            along_hand = (point - hand_start).dot(hand_axis)
            past_wrist = (point - hand_start).dot(wrist_axis)
            relative_to_hand = point - hand_start
            lateral_distance = (relative_to_hand - hand_axis * along_hand).length
            wrist_distance = point_to_segment_distance(point, wrist_start, wrist_end)
            in_hand_range = (
                along_hand >= 0.0
                and along_hand <= 1.15 * hand_length
                and past_wrist >= -0.02 * max(wrist_length, hand_length)
            )
            if not in_hand_range:
                continue
            if lateral_distance > box_half_width:
                continue
            if along_hand < 0.08 * hand_length and lateral_distance > wrist_distance * 1.10:
                continue

            # Push distal hand vertices onto the hand bone so fingertips do not
            # lag behind the hand transform. Remove previous deform weights
            # first; otherwise old arm/torso weights keep pulling fingers back.
            for group in group_map.values():
                try:
                    group.remove([vertex.index])
                except RuntimeError:
                    pass
            if along_hand >= 0.08 * hand_length or past_wrist >= 0.02 * wrist_length:
                hand_group.add([vertex.index], 1.0, "REPLACE")
            else:
                hand_group.add([vertex.index], 0.75, "REPLACE")
                wrist_group.add([vertex.index], 0.25, "REPLACE")


def parent_with_legacy_weights(
    mesh_object: bpy.types.Object,
    armature_object: bpy.types.Object,
    weight_style: str,
) -> str:
    bpy.ops.object.select_all(action="DESELECT")
    mesh_object.select_set(True)
    armature_object.select_set(True)
    bpy.context.view_layer.objects.active = armature_object

    try:
        bpy.ops.object.parent_set(type="ARMATURE_AUTO")
        weighted_vertices, total_vertices, _avg_influences = weight_stats(mesh_object)
        if total_vertices and (weighted_vertices / total_vertices) >= 0.98:
            cleanup_weights_with_influence_masks(mesh_object, armature_object, weight_style)
            rebalance_hand_weights(mesh_object, armature_object)
            return f"automatic_plus_{weight_style}_region_masks_plus_hand_rebalance"
        method = assign_distance_weights(mesh_object, armature_object)
        cleanup_weights_with_influence_masks(mesh_object, armature_object, weight_style)
        rebalance_hand_weights(mesh_object, armature_object)
        return f"{method}_plus_{weight_style}_region_masks_plus_hand_rebalance"
    except RuntimeError:
        method = assign_distance_weights(mesh_object, armature_object)
        cleanup_weights_with_influence_masks(mesh_object, armature_object, weight_style)
        rebalance_hand_weights(mesh_object, armature_object)
        return f"{method}_plus_{weight_style}_region_masks_plus_hand_rebalance"


def parent_with_weights(
    mesh_object: bpy.types.Object,
    armature_object: bpy.types.Object,
    *,
    weight_method: str,
    weight_style: str,
    topcodes: dict[int, Vector],
) -> str:
    if weight_method == "deterministic":
        return assign_deterministic_weights(mesh_object, armature_object, weight_style, topcodes)
    if weight_method == "legacy":
        return parent_with_legacy_weights(mesh_object, armature_object, weight_style)
    raise ValueError(f"Unsupported weight method: {weight_method}")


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


def process_avatar(
    obj_path: Path,
    output_dir: Path,
    weight_method: str,
    enable_ik_controls: bool,
    weight_style: str,
    landmark_overrides: dict[str, dict[str, Vector]],
) -> dict[str, str]:
    clear_scene()
    markers = parse_obj_topcodes(obj_path)
    mesh_object = import_obj(obj_path)
    mesh_object.name = obj_path.stem
    mesh_object.data.name = f"{obj_path.stem}_Mesh"
    vertices = mesh_vertices_world(mesh_object)
    bvh = build_bvh(mesh_object)
    topcodes = topcodes_from_markers(markers, vertices)
    landmarks = derive_landmarks(vertices, bvh, topcodes)
    applied_overrides = apply_landmark_overrides(obj_path.name, landmarks, landmark_overrides)
    armature_object = create_armature(obj_path.stem, landmarks)
    control_count = add_doll_ik_controls(armature_object) if enable_ik_controls else 0
    weight_method_used = parent_with_weights(
        mesh_object,
        armature_object,
        weight_method=weight_method,
        weight_style=weight_style,
        topcodes=topcodes,
    )
    lock_deform_bone_locations(armature_object)
    attach_topcodes(mesh_object, topcodes)
    weighted_vertices, total_vertices, avg_influences = weight_stats(mesh_object)
    unweighted_vertices = total_vertices - weighted_vertices
    validation = validation_warnings(mesh_object, armature_object, topcodes)
    warning_parts = [f"ik_controls={control_count}"]
    if applied_overrides:
        warning_parts.append(f"landmark_overrides={'+'.join(sorted(applied_overrides))}")
    warning_parts.extend(validation)

    blend_path = output_dir / f"{obj_path.stem}.blend"
    save_blend(blend_path)

    return {
        "avatar": obj_path.name,
        "status": "ok",
        "topcodes_found": str(len(markers)),
        "bone_count": str(len(BONE_NAMES)),
        "weight_method": weight_method_used,
        "unweighted_vertices": str(unweighted_vertices),
        "avg_influences": f"{avg_influences:.3f}",
        "validation_warnings": ";".join(validation),
        "output_path": str(blend_path),
        "warnings": ";".join(warning_parts),
    }


def error_row(obj_path: Path, message: str) -> dict[str, str]:
    return {
        "avatar": obj_path.name,
        "status": "error",
        "topcodes_found": "",
        "bone_count": "",
        "weight_method": "",
        "unweighted_vertices": "",
        "avg_influences": "",
        "validation_warnings": "",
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
                "unweighted_vertices",
                "avg_influences",
                "validation_warnings",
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
    landmark_overrides = parse_landmark_overrides(args.landmark_overrides.resolve())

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
            row = process_avatar(
                obj_path,
                output_dir,
                args.weight_method,
                args.enable_ik_controls,
                args.weight_style,
                landmark_overrides,
            )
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
