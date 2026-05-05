#!/usr/bin/env python3
"""Pose a generated rig and report suspicious mesh deformation.

Run with Blender, for example:

    blender --background --python scripts/debug_pose_deformation.py -- \
      --blend output/armature_smooth/1007A.blend \
      --output-dir output/deformation_debug/1007A
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import bpy
from mathutils import Euler, Vector


BONE_TESTS = [
    ("upper_arm_right", (0.0, 0.0, math.radians(-45.0))),
    ("upper_arm_left", (0.0, 0.0, math.radians(45.0))),
    ("elbow_right", (0.0, math.radians(45.0), 0.0)),
    ("elbow_left", (0.0, math.radians(-45.0), 0.0)),
    ("hip_right", (math.radians(35.0), 0.0, 0.0)),
    ("hip_left", (math.radians(35.0), 0.0, 0.0)),
    ("knee_right", (math.radians(-45.0), 0.0, 0.0)),
    ("knee_left", (math.radians(-45.0), 0.0, 0.0)),
]

SIDE_GROUPS = {
    "right": {
        "shoulder_right",
        "upper_arm_right",
        "elbow_right",
        "wrist_right",
        "hand_right",
        "hip_right",
        "knee_right",
        "ankle_right",
        "foot_right",
    },
    "left": {
        "shoulder_left",
        "upper_arm_left",
        "elbow_left",
        "wrist_left",
        "hand_left",
        "hip_left",
        "knee_left",
        "ankle_left",
        "foot_left",
    },
}


def blender_args() -> list[str]:
    return sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--blend", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--top-n", type=int, default=250)
    return parser.parse_args(blender_args())


def find_rig_objects() -> tuple[bpy.types.Object, bpy.types.Object]:
    armatures = [obj for obj in bpy.context.scene.objects if obj.type == "ARMATURE"]
    meshes = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    if not armatures:
        raise RuntimeError("No armature object found in blend file.")
    if not meshes:
        raise RuntimeError("No mesh object found in blend file.")

    armature = max(armatures, key=lambda obj: len(obj.data.bones))
    skinned = [
        obj
        for obj in meshes
        if any(mod.type == "ARMATURE" and mod.object == armature for mod in obj.modifiers)
    ]
    mesh = skinned[0] if skinned else max(meshes, key=lambda obj: len(obj.data.vertices))
    return mesh, armature


def evaluated_vertices(mesh: bpy.types.Object) -> list[Vector]:
    depsgraph = bpy.context.evaluated_depsgraph_get()
    evaluated = mesh.evaluated_get(depsgraph)
    temp_mesh = evaluated.to_mesh()
    try:
        matrix = evaluated.matrix_world.copy()
        return [matrix @ vertex.co for vertex in temp_mesh.vertices]
    finally:
        evaluated.to_mesh_clear()


def dominant_group(mesh: bpy.types.Object, vertex: bpy.types.MeshVertex) -> tuple[str, float]:
    best_name = ""
    best_weight = 0.0
    for group_ref in vertex.groups:
        group = mesh.vertex_groups[group_ref.group]
        if group_ref.weight > best_weight:
            best_name = group.name
            best_weight = group_ref.weight
    return best_name, best_weight


def reset_pose(armature: bpy.types.Object) -> None:
    for pose_bone in armature.pose.bones:
        pose_bone.rotation_mode = "XYZ"
        pose_bone.rotation_euler = (0.0, 0.0, 0.0)
        pose_bone.location = (0.0, 0.0, 0.0)
        pose_bone.scale = (1.0, 1.0, 1.0)
    bpy.context.view_layer.update()


def active_side(bone_name: str) -> str:
    if bone_name.endswith("_right"):
        return "right"
    if bone_name.endswith("_left"):
        return "left"
    return ""


def write_rows(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def analyse_test(
    mesh: bpy.types.Object,
    armature: bpy.types.Object,
    bone_name: str,
    rotation: tuple[float, float, float],
    rest_vertices: list[Vector],
    output_dir: Path,
    top_n: int,
) -> dict[str, object]:
    reset_pose(armature)
    if bone_name not in armature.pose.bones:
        return {"test_bone": bone_name, "status": "missing_bone"}

    pose_bone = armature.pose.bones[bone_name]
    pose_bone.rotation_mode = "XYZ"
    pose_bone.rotation_euler = Euler(rotation, "XYZ")
    bpy.context.view_layer.update()

    posed_vertices = evaluated_vertices(mesh)
    side = active_side(bone_name)
    opposite_side = "left" if side == "right" else "right" if side == "left" else ""
    active_groups = SIDE_GROUPS.get(side, set())
    opposite_groups = SIDE_GROUPS.get(opposite_side, set())

    rows = []
    active_moves = []
    opposite_moves = []
    torso_moves = []
    all_moves = []
    for vertex in mesh.data.vertices:
        rest = rest_vertices[vertex.index]
        posed = posed_vertices[vertex.index]
        displacement = (posed - rest).length
        group_name, group_weight = dominant_group(mesh, vertex)
        all_moves.append(displacement)
        if group_name in active_groups:
            active_moves.append(displacement)
        elif group_name in opposite_groups:
            opposite_moves.append(displacement)
        elif group_name == "spine":
            torso_moves.append(displacement)
        rows.append(
            {
                "vertex": vertex.index,
                "dominant_group": group_name,
                "dominant_weight": f"{group_weight:.4f}",
                "displacement_m": f"{displacement:.5f}",
                "x": f"{rest.x:.5f}",
                "y": f"{rest.y:.5f}",
                "z": f"{rest.z:.5f}",
            }
        )

    rows.sort(key=lambda row: float(row["displacement_m"]), reverse=True)
    write_rows(
        output_dir / f"{bone_name}_top_movers.csv",
        ["vertex", "dominant_group", "dominant_weight", "displacement_m", "x", "y", "z"],
        rows[:top_n],
    )

    active_mean = sum(active_moves) / len(active_moves) if active_moves else 0.0
    opposite_mean = sum(opposite_moves) / len(opposite_moves) if opposite_moves else 0.0
    torso_mean = sum(torso_moves) / len(torso_moves) if torso_moves else 0.0
    max_move = max(all_moves) if all_moves else 0.0
    active_pinned = sum(1 for value in active_moves if value < active_mean * 0.15) if active_mean else 0
    suspicious_opposite = sum(1 for value in opposite_moves if value > active_mean * 0.35) if active_mean else 0
    suspicious_torso = sum(1 for value in torso_moves if value > active_mean * 0.35) if active_mean else 0

    return {
        "test_bone": bone_name,
        "status": "ok",
        "active_vertex_count": len(active_moves),
        "active_mean_move_m": f"{active_mean:.5f}",
        "active_pinned_count": active_pinned,
        "opposite_mean_move_m": f"{opposite_mean:.5f}",
        "opposite_suspicious_count": suspicious_opposite,
        "torso_mean_move_m": f"{torso_mean:.5f}",
        "torso_suspicious_count": suspicious_torso,
        "max_move_m": f"{max_move:.5f}",
    }


def main() -> int:
    args = parse_args()
    blend_path = args.blend.resolve()
    output_dir = args.output_dir.resolve()
    if not blend_path.exists():
        raise FileNotFoundError(f"Blend file does not exist: {blend_path}")

    bpy.ops.wm.open_mainfile(filepath=str(blend_path))
    mesh, armature = find_rig_objects()
    reset_pose(armature)
    rest_vertices = evaluated_vertices(mesh)

    summary_rows = [
        analyse_test(mesh, armature, bone_name, rotation, rest_vertices, output_dir, args.top_n)
        for bone_name, rotation in BONE_TESTS
    ]
    write_rows(
        output_dir / "pose_debug_summary.csv",
        [
            "test_bone",
            "status",
            "active_vertex_count",
            "active_mean_move_m",
            "active_pinned_count",
            "opposite_mean_move_m",
            "opposite_suspicious_count",
            "torso_mean_move_m",
            "torso_suspicious_count",
            "max_move_m",
        ],
        summary_rows,
    )
    print(f"[debug] Mesh: {mesh.name}")
    print(f"[debug] Armature: {armature.name}")
    print(f"[debug] Wrote {output_dir / 'pose_debug_summary.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
