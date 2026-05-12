#!/usr/bin/env python3
r"""
Pose rigged avatars toward a sample avatar using topcode-relative limb angles.

This is intentionally separate from skeleton.py. It reads source OBJ topcodes,
derives the same landmarks as the skeleton stage, compares each target avatar
to a sample avatar in a body-relative coordinate frame, then applies a partial
rotation to matching armature bones.

Example:

    blender --background --python pose_match_topcodes.py -- \
        --input-dir "C:\path\to\armature\input" \
        --blend-dir "C:\path\to\armature\output\armature_weights" \
        --output-dir "C:\path\to\armature\output\pose_matched" \
        --obj-output-dir "C:\path\to\armature\output\pose_matched_obj" \
        --reference 1039A.obj
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import bpy
from mathutils import Quaternion, Vector

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import skeleton as rig


POSE_BONES = [
    ("upper_arm_right", "shoulder_right", "upper_arm_right"),
    ("elbow_right", "upper_arm_right", "elbow_right"),
    ("wrist_right", "elbow_right", "wrist_right"),
    ("hand_right", "wrist_right", "hand_right"),
    ("upper_arm_left", "shoulder_left", "upper_arm_left"),
    ("elbow_left", "upper_arm_left", "elbow_left"),
    ("wrist_left", "elbow_left", "wrist_left"),
    ("hand_left", "wrist_left", "hand_left"),
    ("knee_right", "hip_right", "knee_right"),
    ("ankle_right", "knee_right", "ankle_right"),
    ("foot_right", "ankle_right", "foot_right"),
    ("knee_left", "hip_left", "knee_left"),
    ("ankle_left", "knee_left", "ankle_left"),
    ("foot_left", "ankle_left", "foot_left"),
]

POSE_CHAINS = {
    "arm_right": [
        "shoulder_right",
        "upper_arm_right",
        "elbow_right",
        "wrist_right",
        "hand_right",
    ],
    "arm_left": [
        "shoulder_left",
        "upper_arm_left",
        "elbow_left",
        "wrist_left",
        "hand_left",
    ],
    "leg_right": [
        "hip_right",
        "knee_right",
        "ankle_right",
        "foot_right",
    ],
    "leg_left": [
        "hip_left",
        "knee_left",
        "ankle_left",
        "foot_left",
    ],
}

BONE_TO_CHAIN = {
    "upper_arm_right": "arm_right",
    "elbow_right": "arm_right",
    "wrist_right": "arm_right",
    "hand_right": "arm_right",
    "upper_arm_left": "arm_left",
    "elbow_left": "arm_left",
    "wrist_left": "arm_left",
    "hand_left": "arm_left",
    "knee_right": "leg_right",
    "ankle_right": "leg_right",
    "foot_right": "leg_right",
    "knee_left": "leg_left",
    "ankle_left": "leg_left",
    "foot_left": "leg_left",
}

CHAIN_STEERING_WEIGHTS = {
    "upper_arm_right": 0.40,
    "elbow_right": 0.25,
    "wrist_right": 0.10,
    "upper_arm_left": 0.40,
    "elbow_left": 0.25,
    "wrist_left": 0.10,
    "knee_right": 0.35,
    "ankle_right": 0.18,
    "knee_left": 0.35,
    "ankle_left": 0.18,
}


@dataclass(frozen=True)
class BodyFrame:
    origin: Vector
    lateral: Vector
    depth: Vector
    up: Vector
    scale: float


@dataclass(frozen=True)
class PoseDescriptor:
    landmarks: dict[str, Vector]
    frame: BodyFrame
    directions: dict[str, Vector]
    normalized_lengths: dict[str, float]
    relative_positions: dict[str, Vector]
    chain_lengths: dict[str, float]


def blender_args() -> list[str]:
    return sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=script_dir / "input")
    parser.add_argument(
        "--blend-dir",
        type=Path,
        default=script_dir / "output" / "armature_weights",
        help="Directory with rigged .blend files from skeleton.py.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=script_dir / "output" / "pose_matched",
        help="Directory for posed .blend files.",
    )
    parser.add_argument(
        "--obj-output-dir",
        type=Path,
        default=script_dir / "output" / "pose_matched_obj",
        help="Directory for posed OBJ exports.",
    )
    parser.add_argument(
        "--report-path",
        type=Path,
        default=script_dir / "output" / "pose_matched" / "pose_match_metrics.csv",
    )
    parser.add_argument(
        "--reference",
        default="1039A.obj",
        help="Reference OBJ filename or stem from input-dir. Default: 1039A.obj.",
    )
    parser.add_argument(
        "--strength",
        type=float,
        default=0.65,
        help="0 keeps the original target pose; 1 copies the reference limb angles.",
    )
    parser.add_argument(
        "--chain-target-strength",
        type=float,
        default=0.45,
        help="Blend toward reference joint/end-effector positions inside each limb chain.",
    )
    parser.add_argument(
        "--max-angle-deg",
        type=float,
        default=35.0,
        help="Maximum rotation applied to any one bone.",
    )
    parser.add_argument(
        "--skip-reference",
        action="store_true",
        help="Do not write a posed copy of the reference avatar.",
    )
    return parser.parse_args(blender_args())


def normalized(vector: Vector, fallback: Vector) -> Vector:
    if vector.length > 1e-8:
        return vector.normalized()
    return fallback.normalized()


def make_body_frame(landmarks: dict[str, Vector]) -> BodyFrame:
    origin = landmarks["hip_center"]
    up = normalized(landmarks["spine_head"] - origin, Vector((0.0, 0.0, 1.0)))
    lateral = normalized(
        landmarks["shoulder_right"] - landmarks["shoulder_left"],
        Vector((1.0, 0.0, 0.0)),
    )
    depth = normalized(lateral.cross(up), Vector((0.0, -1.0, 0.0)))
    lateral = normalized(up.cross(depth), lateral)
    scale = max((landmarks["spine_head"] - origin).length, 1e-6)
    return BodyFrame(origin=origin, lateral=lateral, depth=depth, up=up, scale=scale)


def vector_to_frame(vector: Vector, frame: BodyFrame) -> Vector:
    return Vector(
        (
            vector.dot(frame.lateral),
            vector.dot(frame.depth),
            vector.dot(frame.up),
        )
    )


def vector_from_frame(vector: Vector, frame: BodyFrame) -> Vector:
    return (
        frame.lateral * vector.x
        + frame.depth * vector.y
        + frame.up * vector.z
    )


def slerp_direction(start: Vector, end: Vector, factor: float) -> Vector:
    start = normalized(start, Vector((1.0, 0.0, 0.0)))
    end = normalized(end, start)
    dot = max(-1.0, min(1.0, start.dot(end)))
    if dot > 0.9995:
        return normalized(start.lerp(end, factor), start)
    angle = math.acos(dot)
    sin_angle = math.sin(angle)
    a = math.sin((1.0 - factor) * angle) / sin_angle
    b = math.sin(factor * angle) / sin_angle
    return normalized(start * a + end * b, start)


def clamp_quaternion_angle(rotation: Quaternion, max_angle_rad: float) -> Quaternion:
    angle = rotation.angle
    if angle <= max_angle_rad or angle <= 1e-8:
        return rotation
    axis = rotation.axis
    return Quaternion(axis, max_angle_rad)


def chain_length(landmarks: dict[str, Vector], chain: list[str]) -> float:
    total = 0.0
    for start_name, end_name in zip(chain, chain[1:]):
        total += (landmarks[end_name] - landmarks[start_name]).length
    return max(total, 1e-6)


def chain_relative_positions(
    landmarks: dict[str, Vector],
    frame: BodyFrame,
) -> tuple[dict[str, Vector], dict[str, float]]:
    relative_positions: dict[str, Vector] = {}
    chain_lengths: dict[str, float] = {}
    for chain_name, chain in POSE_CHAINS.items():
        root = landmarks[chain[0]]
        length = chain_length(landmarks, chain)
        chain_lengths[chain_name] = length
        for joint_name in chain[1:]:
            offset = landmarks[joint_name] - root
            relative_positions[joint_name] = vector_to_frame(offset, frame) / length
    return relative_positions, chain_lengths


def descriptor_from_obj(obj_path: Path) -> PoseDescriptor:
    rig.clear_scene()
    markers = rig.parse_obj_topcodes(obj_path)
    mesh_object = rig.import_obj(obj_path)
    vertices = rig.mesh_vertices_world(mesh_object)
    bvh = rig.build_bvh(mesh_object)
    topcodes = rig.topcodes_from_markers(markers, vertices)
    landmarks = rig.derive_landmarks(vertices, bvh, topcodes)
    frame = make_body_frame(landmarks)

    directions: dict[str, Vector] = {}
    normalized_lengths: dict[str, float] = {}
    for bone_name, start_name, end_name in POSE_BONES:
        segment = landmarks[end_name] - landmarks[start_name]
        directions[bone_name] = normalized(vector_to_frame(segment, frame), Vector((1.0, 0.0, 0.0)))
        normalized_lengths[bone_name] = segment.length / frame.scale
    relative_positions, chain_lengths = chain_relative_positions(landmarks, frame)

    return PoseDescriptor(
        landmarks=landmarks,
        frame=frame,
        directions=directions,
        normalized_lengths=normalized_lengths,
        relative_positions=relative_positions,
        chain_lengths=chain_lengths,
    )


def obj_path_for_reference(input_dir: Path, reference: str) -> Path:
    candidate = Path(reference)
    if candidate.is_absolute() and candidate.exists():
        return candidate
    name = candidate.name
    direct = input_dir / name
    if direct.exists():
        return direct
    stem = candidate.stem if candidate.suffix else candidate.name
    for suffix in (".obj", ".OBJ"):
        path = input_dir / f"{stem}{suffix}"
        if path.exists():
            return path
    raise FileNotFoundError(f"Reference OBJ was not found: {reference}")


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


def reset_pose(armature: bpy.types.Object) -> None:
    for pose_bone in armature.pose.bones:
        pose_bone.rotation_mode = "QUATERNION"
        pose_bone.rotation_quaternion = Quaternion()
        pose_bone.location = (0.0, 0.0, 0.0)
        pose_bone.scale = (1.0, 1.0, 1.0)
    bpy.context.view_layer.update()


def chain_joint_target(
    reference: PoseDescriptor,
    target: PoseDescriptor,
    chain_name: str,
    joint_name: str,
) -> Vector:
    root_name = POSE_CHAINS[chain_name][0]
    root = target.landmarks[root_name]
    relative = reference.relative_positions[joint_name]
    target_chain_length = target.chain_lengths[chain_name]
    return root + vector_from_frame(relative * target_chain_length, target.frame)


def chain_target_direction(
    reference: PoseDescriptor,
    target: PoseDescriptor,
    bone_name: str,
    start_name: str,
    end_name: str,
) -> Vector:
    chain_name = BONE_TO_CHAIN[bone_name]
    chain = POSE_CHAINS[chain_name]
    root_name = chain[0]
    if start_name == root_name:
        start = target.landmarks[start_name]
    else:
        start = chain_joint_target(reference, target, chain_name, start_name)
    end = chain_joint_target(reference, target, chain_name, end_name)
    return normalized(end - start, target.landmarks[end_name] - target.landmarks[start_name])


def chain_steering_direction(
    reference: PoseDescriptor,
    target: PoseDescriptor,
    bone_name: str,
    start_name: str,
    segment_target: Vector,
) -> Vector:
    steering_weight = CHAIN_STEERING_WEIGHTS.get(bone_name, 0.0)
    if steering_weight <= 0.0:
        return segment_target

    chain_name = BONE_TO_CHAIN[bone_name]
    end_effector_name = POSE_CHAINS[chain_name][-1]
    end_effector_target = chain_joint_target(
        reference,
        target,
        chain_name,
        end_effector_name,
    )
    endpoint_direction = normalized(
        end_effector_target - target.landmarks[start_name],
        segment_target,
    )
    return slerp_direction(segment_target, endpoint_direction, steering_weight)


def relative_position_error(
    reference: PoseDescriptor,
    target: PoseDescriptor,
    chain_name: str,
    joint_name: str,
) -> float:
    reference_relative = reference.relative_positions[joint_name]
    target_relative = target.relative_positions[joint_name]
    return (target_relative - reference_relative).length


def apply_pose_match(
    armature: bpy.types.Object,
    reference: PoseDescriptor,
    target: PoseDescriptor,
    strength: float,
    chain_target_strength: float,
    max_angle_rad: float,
) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    strength = max(0.0, min(1.0, strength))
    chain_target_strength = max(0.0, min(1.0, chain_target_strength))

    for bone_name, start_name, end_name in POSE_BONES:
        pose_bone = armature.pose.bones.get(bone_name)
        if pose_bone is None:
            rows.append({"bone": bone_name, "status": "missing_bone"})
            continue

        target_dir_frame = target.directions[bone_name]
        reference_dir_frame = reference.directions[bone_name]
        segment_match_frame = slerp_direction(target_dir_frame, reference_dir_frame, strength)
        segment_match_world = normalized(
            vector_from_frame(segment_match_frame, target.frame),
            target.landmarks[end_name] - target.landmarks[start_name],
        )
        chain_match_world = chain_target_direction(
            reference,
            target,
            bone_name,
            start_name,
            end_name,
        )
        chain_match_world = chain_steering_direction(
            reference,
            target,
            bone_name,
            start_name,
            chain_match_world,
        )
        chain_match_frame = normalized(
            vector_to_frame(chain_match_world, target.frame),
            segment_match_frame,
        )
        matched_dir_frame = slerp_direction(
            segment_match_frame,
            chain_match_frame,
            chain_target_strength,
        )
        desired_world_dir = normalized(
            vector_from_frame(matched_dir_frame, target.frame),
            target.landmarks[end_name] - target.landmarks[start_name],
        )
        current_world_dir = normalized(
            target.landmarks[end_name] - target.landmarks[start_name],
            desired_world_dir,
        )

        world_delta = current_world_dir.rotation_difference(desired_world_dir)
        world_delta = clamp_quaternion_angle(world_delta, max_angle_rad)
        rest_rotation = armature.matrix_world.to_quaternion() @ pose_bone.bone.matrix_local.to_quaternion()
        local_delta = rest_rotation.inverted() @ world_delta @ rest_rotation

        pose_bone.rotation_mode = "QUATERNION"
        pose_bone.rotation_quaternion = local_delta @ pose_bone.rotation_quaternion

        original_angle = math.degrees(target_dir_frame.angle(reference_dir_frame))
        chain_angle = math.degrees(target_dir_frame.angle(chain_match_frame))
        applied_angle = math.degrees(world_delta.angle)
        chain_name = BONE_TO_CHAIN[bone_name]
        rows.append(
            {
                "bone": bone_name,
                "status": "ok",
                "target_reference_angle_deg": f"{original_angle:.3f}",
                "chain_target_angle_deg": f"{chain_angle:.3f}",
                "applied_angle_deg": f"{applied_angle:.3f}",
                "reference_length_norm": f"{reference.normalized_lengths[bone_name]:.5f}",
                "target_length_norm": f"{target.normalized_lengths[bone_name]:.5f}",
                "end_relative_error_before": f"{relative_position_error(reference, target, chain_name, end_name):.5f}",
            }
        )

    bpy.context.view_layer.update()
    return rows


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


def write_report(report_path: Path, rows: list[dict[str, str]]) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "avatar",
        "status",
        "bone",
        "target_reference_angle_deg",
        "chain_target_angle_deg",
        "applied_angle_deg",
        "reference_length_norm",
        "target_length_norm",
        "end_relative_error_before",
        "output_blend",
        "output_obj",
        "warnings",
    ]
    with report_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def process_avatar(
    obj_path: Path,
    reference_obj_path: Path,
    reference: PoseDescriptor,
    blend_dir: Path,
    output_dir: Path,
    obj_output_dir: Path,
    strength: float,
    chain_target_strength: float,
    max_angle_rad: float,
    skip_reference: bool,
) -> list[dict[str, str]]:
    if skip_reference and obj_path.resolve() == reference_obj_path.resolve():
        return []

    target = descriptor_from_obj(obj_path)
    blend_path = blend_dir / f"{obj_path.stem}.blend"
    if not blend_path.exists():
        raise FileNotFoundError(f"Missing rigged blend for {obj_path.name}: {blend_path}")

    bpy.ops.wm.open_mainfile(filepath=str(blend_path))
    mesh_object, armature = find_rig_objects()
    reset_pose(armature)
    bone_rows = apply_pose_match(
        armature,
        reference,
        target,
        strength,
        chain_target_strength,
        max_angle_rad,
    )

    output_blend = output_dir / f"{obj_path.stem}.blend"
    output_obj = obj_output_dir / f"{obj_path.stem}.obj"
    output_blend.parent.mkdir(parents=True, exist_ok=True)
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(output_blend))
    export_obj(mesh_object, output_obj)

    rows: list[dict[str, str]] = []
    for row in bone_rows:
        rows.append(
            {
                "avatar": obj_path.name,
                "status": row.get("status", "ok"),
                "bone": row.get("bone", ""),
                "target_reference_angle_deg": row.get("target_reference_angle_deg", ""),
                "chain_target_angle_deg": row.get("chain_target_angle_deg", ""),
                "applied_angle_deg": row.get("applied_angle_deg", ""),
                "reference_length_norm": row.get("reference_length_norm", ""),
                "target_length_norm": row.get("target_length_norm", ""),
                "end_relative_error_before": row.get("end_relative_error_before", ""),
                "output_blend": str(output_blend),
                "output_obj": str(output_obj),
                "warnings": "",
            }
        )
    return rows


def main() -> int:
    args = parse_args()
    input_dir = args.input_dir.resolve()
    blend_dir = args.blend_dir.resolve()
    output_dir = args.output_dir.resolve()
    obj_output_dir = args.obj_output_dir.resolve()
    report_path = args.report_path.resolve()
    reference_obj_path = obj_path_for_reference(input_dir, args.reference).resolve()

    if not input_dir.exists():
        print(f"Input directory does not exist: {input_dir}")
        return 1
    if not blend_dir.exists():
        print(f"Blend directory does not exist: {blend_dir}")
        return 1

    print(f"[pose] Reference: {reference_obj_path.name}")
    reference = descriptor_from_obj(reference_obj_path)

    rows: list[dict[str, str]] = []
    failures = 0
    for obj_path in sorted(input_dir.glob("*.obj")):
        print(f"[pose] Processing {obj_path.name}")
        try:
            rows.extend(
                process_avatar(
                    obj_path.resolve(),
                    reference_obj_path,
                    reference,
                    blend_dir,
                    output_dir,
                    obj_output_dir,
                    args.strength,
                    args.chain_target_strength,
                    math.radians(max(0.0, args.max_angle_deg)),
                    args.skip_reference,
                )
            )
        except Exception as exc:  # noqa: BLE001
            failures += 1
            rows.append(
                {
                    "avatar": obj_path.name,
                    "status": "error",
                    "bone": "",
                    "target_reference_angle_deg": "",
                    "chain_target_angle_deg": "",
                    "applied_angle_deg": "",
                    "reference_length_norm": "",
                    "target_length_norm": "",
                    "end_relative_error_before": "",
                    "output_blend": "",
                    "output_obj": "",
                    "warnings": str(exc),
                }
            )
            print(f"[pose] Failed {obj_path.name}: {exc}")

    write_report(report_path, rows)
    print(f"[pose] Wrote report: {report_path}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
