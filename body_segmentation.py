#!/usr/bin/env python3
r"""
Create body-part segmentation masks for topcode-annotated avatar OBJ files.

This script is intentionally separate from skeleton.py. It imports the existing
OBJ/topcode/landmark helpers, then writes SEG_* vertex groups and colored face
materials so segmentation can be checked before rig weighting uses it.
"""

from __future__ import annotations

import argparse
import csv
import heapq
import sys
from collections import Counter
from pathlib import Path

import bpy
from mathutils import Vector

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import skeleton as rig


DETAILED_REGIONS = [
    "torso",
    "right_upper_arm",
    "right_armpit",
    "right_forearm",
    "right_hand",
    "left_upper_arm",
    "left_armpit",
    "left_forearm",
    "left_hand",
    "right_thigh",
    "right_shin",
    "right_foot",
    "left_thigh",
    "left_shin",
    "left_foot",
]

AGGREGATE_REGIONS = [
    "torso",
    "right_arm",
    "left_arm",
    "right_leg",
    "left_leg",
]

REGION_COLORS = {
    "torso": (0.78, 0.78, 0.78, 1.0),
    "right_upper_arm": (0.95, 0.34, 0.28, 1.0),
    "right_armpit": (1.00, 0.05, 0.60, 1.0),
    "right_forearm": (0.95, 0.55, 0.25, 1.0),
    "right_hand": (1.00, 0.80, 0.25, 1.0),
    "left_upper_arm": (0.25, 0.48, 0.95, 1.0),
    "left_armpit": (0.55, 0.10, 1.00, 1.0),
    "left_forearm": (0.25, 0.70, 0.95, 1.0),
    "left_hand": (0.25, 0.90, 1.00, 1.0),
    "right_thigh": (0.48, 0.80, 0.35, 1.0),
    "right_shin": (0.30, 0.70, 0.25, 1.0),
    "right_foot": (0.20, 0.55, 0.20, 1.0),
    "left_thigh": (0.70, 0.42, 0.85, 1.0),
    "left_shin": (0.62, 0.30, 0.80, 1.0),
    "left_foot": (0.48, 0.20, 0.66, 1.0),
}

DEBUG_COLORS = {
    "armpit_topcode": (1.0, 0.05, 0.05, 1.0),
    "armpit_midpoint": (1.0, 0.9, 0.05, 1.0),
    "upper_arm_projection": (0.05, 1.0, 0.2, 1.0),
    "armpit_cut": (0.75, 0.05, 1.0, 1.0),
    "projection_line": (1.0, 1.0, 1.0, 1.0),
    "segmentation_boundary": (0.0, 0.0, 0.0, 1.0),
}


def blender_args() -> list[str]:
    if "--" not in sys.argv:
        return []
    return sys.argv[sys.argv.index("--") + 1 :]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=SCRIPT_DIR / "input")
    parser.add_argument("--output-dir", type=Path, default=SCRIPT_DIR / "output" / "body_segmentation")
    parser.add_argument(
        "--report-path",
        type=Path,
        default=SCRIPT_DIR / "output" / "body_segmentation" / "segmentation_report.csv",
    )
    parser.add_argument(
        "--method",
        choices=("proxy", "coarse", "grow"),
        default="proxy",
        help="proxy uses topcode-derived body volumes; coarse uses direct rules; grow is experimental mesh-region growing.",
    )
    return parser.parse_args(blender_args())


def aggregate_region(region: str) -> str:
    if region == "torso":
        return "torso"
    if region.startswith("right_") and region in {"right_upper_arm", "right_armpit", "right_forearm", "right_hand"}:
        return "right_arm"
    if region.startswith("left_") and region in {"left_upper_arm", "left_armpit", "left_forearm", "left_hand"}:
        return "left_arm"
    if region.startswith("right_"):
        return "right_leg"
    if region.startswith("left_"):
        return "left_leg"
    return "torso"


def make_segments_from_landmarks(landmarks: dict[str, Vector]) -> dict[str, tuple[Vector, Vector, float]]:
    pairs = {
        "spine": ("hip_center", "spine_head"),
        "upper_arm_right": ("shoulder_right", "upper_arm_right"),
        "elbow_right": ("upper_arm_right", "elbow_right"),
        "wrist_right": ("elbow_right", "wrist_right"),
        "hand_right": ("wrist_right", "hand_right"),
        "upper_arm_left": ("shoulder_left", "upper_arm_left"),
        "elbow_left": ("upper_arm_left", "elbow_left"),
        "wrist_left": ("elbow_left", "wrist_left"),
        "hand_left": ("wrist_left", "hand_left"),
        "knee_right": ("hip_right", "knee_right"),
        "ankle_right": ("knee_right", "ankle_right"),
        "foot_right": ("ankle_right", "foot_right"),
        "knee_left": ("hip_left", "knee_left"),
        "ankle_left": ("knee_left", "ankle_left"),
        "foot_left": ("ankle_left", "foot_left"),
    }
    segments: dict[str, tuple[Vector, Vector, float]] = {}
    for name, (start_name, end_name) in pairs.items():
        if start_name not in landmarks or end_name not in landmarks:
            continue
        start = landmarks[start_name]
        end = landmarks[end_name]
        segments[name] = (start, end, max((end - start).length, 0.02))
    return segments


def point_in_hand_box(point: Vector, side: str, segments: dict[str, tuple[Vector, Vector, float]]) -> bool:
    hand_name = f"hand_{side}"
    wrist_name = f"wrist_{side}"
    if hand_name not in segments or wrist_name not in segments:
        return False

    hand_start, hand_midpoint, _hand_length = segments[hand_name]
    wrist_start, _wrist_end, wrist_length = segments[wrist_name]
    hand_tip = hand_start + (hand_midpoint - hand_start) * 2.15
    hand_axis = hand_tip - hand_start
    hand_length = hand_axis.length
    if hand_length <= 1e-8:
        return False
    hand_axis.normalize()

    wrist_axis = hand_start - wrist_start
    if wrist_axis.length <= 1e-8:
        wrist_axis = hand_axis.copy()
    else:
        wrist_axis.normalize()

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

    height_scale = rig.body_height_scale(segments)
    relative = point - hand_start
    along = relative.dot(hand_axis)
    past_wrist = (point - hand_start).dot(wrist_axis)
    half_width = max(0.105, 0.055 * height_scale)
    return (
        -0.05 * hand_length <= along <= 1.35 * hand_length
        and past_wrist >= -0.04 * max(wrist_length, hand_length)
        and abs(relative.dot(side_axis)) <= half_width
        and abs(relative.dot(height_axis)) <= half_width
    )


def point_in_foot_box(point: Vector, side: str, segments: dict[str, tuple[Vector, Vector, float]]) -> bool:
    ankle_name = f"ankle_{side}"
    foot_name = f"foot_{side}"
    if ankle_name not in segments or foot_name not in segments:
        return False
    height_scale = rig.body_height_scale(segments)
    _ankle_head, ankle_tail, _ankle_length = segments[ankle_name]
    foot_head, _foot_tail, _foot_length = segments[foot_name]
    relative = point - foot_head
    forward = relative.dot(Vector((0.0, -1.0, 0.0)))
    lateral = abs(relative.dot(Vector((1.0, 0.0, 0.0))))
    return (
        point.z <= ankle_tail.z + 0.018
        and -max(0.16, 0.10 * height_scale) <= forward <= max(0.24, 0.15 * height_scale)
        and lateral <= max(0.12, 0.07 * height_scale)
    )


def point_in_limb_corridor(
    point: Vector,
    chain: list[tuple[str, float, float, float]],
    segments: dict[str, tuple[Vector, Vector, float]],
) -> bool:
    for bone_name, half_width, start_pad, end_pad in chain:
        if bone_name not in segments:
            continue
        start, end, _length = segments[bone_name]
        if rig.point_in_segment_corridor(point, start, end, half_width, start_pad, end_pad):
            return True
    return False


def normalized_capsule_distance(point: Vector, start: Vector, end: Vector, radius: float) -> float:
    return rig.point_to_segment_distance(point, start, end) / max(radius, 1e-6)


def normalized_box_distance(
    point: Vector,
    center: Vector,
    axes: tuple[Vector, Vector, Vector],
    half_extents: tuple[float, float, float],
) -> float:
    excess_sq = 0.0
    relative = point - center
    for axis, half_extent in zip(axes, half_extents):
        value = abs(relative.dot(axis)) - half_extent
        if value > 0.0:
            excess_sq += (value / max(half_extent, 1e-6)) ** 2
    return excess_sq ** 0.5


def local_box_axes(main_axis: Vector) -> tuple[Vector, Vector, Vector]:
    axis = main_axis.copy()
    if axis.length <= 1e-8:
        axis = Vector((1.0, 0.0, 0.0))
    axis.normalize()
    up = Vector((0.0, 0.0, 1.0))
    if abs(axis.dot(up)) > 0.90:
        up = Vector((0.0, 1.0, 0.0))
    side = axis.cross(up)
    if side.length <= 1e-8:
        side = Vector((1.0, 0.0, 0.0))
    side.normalize()
    height = side.cross(axis)
    if height.length <= 1e-8:
        height = Vector((0.0, 0.0, 1.0))
    height.normalize()
    return axis, side, height


def proxy_side_allowed(
    point: Vector,
    side: str,
    segments: dict[str, tuple[Vector, Vector, float]],
    margin: float,
) -> bool:
    center_x = rig.body_center_x(segments)
    right_sign = rig.rig_side_sign(segments)
    side_factor = 1.0 if side == "right" else -1.0
    return side_factor * rig.signed_side_value(point, center_x, right_sign) >= -margin


def armpit_topcode_specs() -> dict[str, dict[str, int]]:
    return {
        "right": {"shoulder": 61, "front": 87, "back": 91},
        "left": {"shoulder": 79, "front": 93, "back": 103},
    }


def percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    sorted_values = sorted(values)
    index = max(0, min(len(sorted_values) - 1, int(round((len(sorted_values) - 1) * fraction))))
    return sorted_values[index]


def estimate_armpit_cuts(
    vertices: list[Vector],
    topcodes: dict[int, Vector],
    landmarks: dict[str, Vector],
    segments: dict[str, tuple[Vector, Vector, float]],
) -> dict[str, dict[str, object]]:
    cuts: dict[str, dict[str, object]] = {}
    height_scale = rig.body_height_scale(segments)
    center_x = rig.body_center_x(segments)
    right_sign = rig.rig_side_sign(segments)
    for side, codes in armpit_topcode_specs().items():
        if any(code not in topcodes for code in codes.values()) or f"upper_arm_{side}" not in landmarks:
            continue
        front = topcodes[codes["front"]]
        back = topcodes[codes["back"]]
        shoulder = topcodes[codes["shoulder"]]
        midpoint = (front + back) * 0.5
        projection = landmarks[f"upper_arm_{side}"]
        outward = projection - midpoint
        outward_length = outward.length
        if outward_length <= 1e-6:
            continue
        outward.normalize()

        front_back = back - front
        front_back_length = front_back.length
        if front_back_length <= 1e-6:
            front_back = Vector((0.0, 1.0, 0.0))
            front_back_length = 0.08 * height_scale
        else:
            front_back.normalize()

        side_factor = 1.0 if side == "right" else -1.0
        candidates: list[float] = []
        band_half_width = max(0.08 * height_scale, front_back_length * 0.95)
        min_z = min(midpoint.z, shoulder.z) - 0.12 * height_scale
        max_z = max(midpoint.z, shoulder.z) + 0.10 * height_scale
        for vertex in vertices:
            if not (min_z <= vertex.z <= max_z):
                continue
            if side_factor * rig.signed_side_value(vertex, center_x, right_sign) < -0.03 * height_scale:
                continue
            local = vertex - midpoint
            if abs(local.dot(front_back)) > band_half_width:
                continue
            t = local.dot(outward)
            if -0.08 * height_scale <= t <= outward_length * 1.25:
                candidates.append(t)

        positive = [value for value in candidates if value >= 0.0]
        if len(positive) >= 20:
            raw_cut = percentile(positive, 0.14)
        else:
            raw_cut = outward_length * 0.12
        cut = max(0.010 * height_scale, min(raw_cut, outward_length * 0.32))
        cuts[side] = {
            "midpoint": midpoint,
            "front": front,
            "back": back,
            "shoulder": shoulder,
            "projection": projection,
            "outward": outward,
            "front_back": front_back,
            "front_back_length": front_back_length,
            "band_half_width": band_half_width,
            "min_z": min_z,
            "max_z": max_z,
            "cut": cut,
            "candidate_count": len(candidates),
        }
    return cuts


def armpit_cut_allows_arm(point: Vector, side: str, armpit_cuts: dict[str, dict[str, object]]) -> bool:
    cut = armpit_cuts.get(side)
    if cut is None:
        return True
    midpoint = cut["midpoint"]
    outward = cut["outward"]
    front_back = cut["front_back"]
    band_half_width = float(cut["band_half_width"])
    min_z = float(cut["min_z"])
    max_z = float(cut["max_z"])
    local = point - midpoint
    if not (min_z <= point.z <= max_z):
        return True
    if abs(local.dot(front_back)) > band_half_width:
        return True
    return local.dot(outward) >= float(cut["cut"])


def point_in_armpit_zone(
    point: Vector,
    side: str,
    segments: dict[str, tuple[Vector, Vector, float]],
    armpit_cuts: dict[str, dict[str, object]] | None,
) -> bool:
    if armpit_cuts is None:
        return False
    cut = armpit_cuts.get(side)
    if cut is None:
        return False

    height_scale = rig.body_height_scale(segments)
    center_x = rig.body_center_x(segments)
    right_sign = rig.rig_side_sign(segments)
    side_factor = 1.0 if side == "right" else -1.0
    if side_factor * rig.signed_side_value(point, center_x, right_sign) < -0.015 * height_scale:
        return False

    midpoint = cut["midpoint"]
    outward = cut["outward"]
    front_back = cut["front_back"]
    local = point - midpoint
    projection_distance = (cut["projection"] - midpoint).length
    band_half_width = min(
        float(cut["band_half_width"]) * 0.52,
        max(0.045 * height_scale, 0.36 * projection_distance),
    )
    if abs(local.dot(front_back)) > band_half_width:
        return False

    vertical_margin = max(0.045 * height_scale, 0.22 * projection_distance)
    min_z = min(cut["front"].z, cut["back"].z, cut["shoulder"].z) - vertical_margin
    max_z = max(cut["front"].z, cut["back"].z, cut["shoulder"].z) + vertical_margin
    if not (min_z <= point.z <= max_z):
        return False

    outward_value = local.dot(outward)
    cut_value = float(cut["cut"])
    inner_margin = max(0.012 * height_scale, 0.045 * projection_distance)
    outer_margin = max(0.020 * height_scale, 0.075 * projection_distance)
    if not (cut_value - inner_margin <= outward_value <= cut_value + outer_margin):
        return False

    upper_name = f"upper_arm_{side}"
    elbow_name = f"elbow_{side}"
    if upper_name not in segments or elbow_name not in segments:
        return True
    upper_distance = min(
        rig.point_to_segment_distance(point, segments[upper_name][0], segments[upper_name][1]),
        rig.point_to_segment_distance(point, segments[elbow_name][0], segments[elbow_name][1]),
    )
    outer_arm_distance = (point - cut["projection"]).length
    torso_distance = abs(outward_value)
    if outer_arm_distance < torso_distance * 0.65:
        return False
    return upper_distance <= max(0.115, 0.070 * height_scale)


def proxy_arm_score(
    point: Vector,
    side: str,
    region: str,
    topcodes: dict[int, Vector],
    segments: dict[str, tuple[Vector, Vector, float]],
    armpit_cuts: dict[str, dict[str, object]] | None = None,
) -> float:
    height_scale = rig.body_height_scale(segments)
    if not proxy_side_allowed(point, side, segments, 0.015 * height_scale):
        return float("inf")
    if region != "hand" and not rig.armpit_plane_allows_arm(point, side, topcodes, segments):
        return float("inf")
    if region == "upper_arm" and armpit_cuts is not None and not armpit_cut_allows_arm(point, side, armpit_cuts):
        return 3.5

    if region == "upper_arm":
        names = (f"upper_arm_{side}", f"elbow_{side}")
        radius = max(0.165, 0.095 * height_scale)
    elif region == "forearm":
        names = (f"wrist_{side}",)
        radius = max(0.130, 0.072 * height_scale)
    else:
        return 0.0 if point_in_hand_box(point, side, segments) else float("inf")

    distances = [
        normalized_capsule_distance(point, segments[name][0], segments[name][1], radius)
        for name in names
        if name in segments
    ]
    if not distances:
        return float("inf")
    score = min(distances)
    if region == "upper_arm":
        elbow_start = segments[f"elbow_{side}"][0]
        wrist_end = segments[f"wrist_{side}"][1]
        forearm_distance = rig.point_to_segment_distance(point, elbow_start, wrist_end)
        upper_distance = min(
            rig.point_to_segment_distance(point, segments[f"upper_arm_{side}"][0], segments[f"upper_arm_{side}"][1]),
            rig.point_to_segment_distance(point, segments[f"elbow_{side}"][0], segments[f"elbow_{side}"][1]),
        )
        if forearm_distance < upper_distance * 0.75:
            score += 2.0
    return score


def proxy_leg_score(
    point: Vector,
    side: str,
    region: str,
    segments: dict[str, tuple[Vector, Vector, float]],
) -> float:
    height_scale = rig.body_height_scale(segments)
    if not proxy_side_allowed(point, side, segments, 0.012 * height_scale):
        return float("inf")

    hip_z = rig.hip_plane_z_at(point, segments)
    if hip_z is None:
        return float("inf")
    if region != "foot" and point.z > hip_z + 0.018 * height_scale:
        return float("inf")

    if region == "foot":
        return 0.0 if point_in_foot_box(point, side, segments) else float("inf")
    if region == "thigh":
        name = f"knee_{side}"
        radius = max(0.175, 0.105 * height_scale)
    elif region == "shin":
        name = f"ankle_{side}"
        radius = max(0.125, 0.075 * height_scale)
    else:
        return float("inf")
    if name not in segments:
        return float("inf")

    score = normalized_capsule_distance(point, segments[name][0], segments[name][1], radius)
    knee_z = segments[f"knee_{side}"][1].z
    if region == "thigh" and point.z < knee_z - 0.035 * height_scale:
        score += 1.25
    if region == "shin" and point.z > knee_z + 0.035 * height_scale:
        score += 1.25
    return score


def proxy_torso_score(point: Vector, segments: dict[str, tuple[Vector, Vector, float]]) -> float:
    spine = segments.get("spine")
    if spine is None:
        return 1.0
    height_scale = rig.body_height_scale(segments)
    center_x = rig.body_center_x(segments)
    hip_z = spine[0].z
    shoulder_z = spine[1].z
    torso_height = max(shoulder_z - hip_z, 0.25)
    center = Vector((center_x, (spine[0].y + spine[1].y) * 0.5, (hip_z + shoulder_z) * 0.5))
    dx = abs(point.x - center.x) / max(0.30 * height_scale, 0.18)
    dy = abs(point.y - center.y) / max(0.20 * height_scale, 0.12)
    dz = abs(point.z - center.z) / max(0.62 * torso_height, 0.18)
    score = max(dx, dy, dz)
    hip_plane_z = rig.hip_plane_z_at(point, segments)
    if hip_plane_z is not None and point.z < hip_plane_z - 0.05 * height_scale:
        score += 1.4
    if point.z > shoulder_z + 0.14 * height_scale:
        score += 0.9
    return score


def classify_vertex_proxy(
    point: Vector,
    topcodes: dict[int, Vector],
    segments: dict[str, tuple[Vector, Vector, float]],
    armpit_cuts: dict[str, dict[str, object]] | None = None,
) -> str:
    for side in ("right", "left"):
        if point_in_armpit_zone(point, side, segments, armpit_cuts):
            return f"{side}_armpit"

    scores: list[tuple[str, float]] = [("torso", proxy_torso_score(point, segments))]
    for side in ("right", "left"):
        scores.extend(
            [
                (f"{side}_hand", proxy_arm_score(point, side, "hand", topcodes, segments)),
                (f"{side}_forearm", proxy_arm_score(point, side, "forearm", topcodes, segments, armpit_cuts)),
                (f"{side}_upper_arm", proxy_arm_score(point, side, "upper_arm", topcodes, segments, armpit_cuts)),
                (f"{side}_foot", proxy_leg_score(point, side, "foot", segments)),
                (f"{side}_shin", proxy_leg_score(point, side, "shin", segments)),
                (f"{side}_thigh", proxy_leg_score(point, side, "thigh", segments)),
            ]
        )
    region, score = min(scores, key=lambda item: item[1])
    return region if score < 1.65 else "torso"


def classify_arm_point(
    point: Vector,
    side: str,
    topcodes: dict[int, Vector],
    segments: dict[str, tuple[Vector, Vector, float]],
) -> str | None:
    if point_in_hand_box(point, side, segments):
        return f"{side}_hand"

    center_x = rig.body_center_x(segments)
    right_sign = rig.rig_side_sign(segments)
    height_scale = rig.body_height_scale(segments)
    side_factor = 1.0 if side == "right" else -1.0
    if side_factor * rig.signed_side_value(point, center_x, right_sign) < max(0.020, 0.012 * height_scale):
        return None
    if not rig.armpit_plane_allows_arm(point, side, topcodes, segments):
        return None

    arm_width = max(0.105, 0.060 * height_scale)
    shoulder_width = max(0.130, 0.075 * height_scale)
    forearm_width = max(0.095, 0.052 * height_scale)
    if point_in_limb_corridor(
        point,
        [
            (f"upper_arm_{side}", shoulder_width, 0.12, 0.55),
            (f"elbow_{side}", arm_width, 0.22, 0.10),
            (f"wrist_{side}", forearm_width, 0.08, 0.04),
        ],
        segments,
    ):
        wrist_tail = segments[f"wrist_{side}"][1]
        d_upper = min(
            rig.point_to_segment_distance(point, segments[f"upper_arm_{side}"][0], segments[f"upper_arm_{side}"][1]),
            rig.point_to_segment_distance(point, segments[f"elbow_{side}"][0], segments[f"elbow_{side}"][1]),
        )
        d_forearm = rig.point_to_segment_distance(point, segments[f"wrist_{side}"][0], wrist_tail)
        if d_forearm < d_upper:
            return f"{side}_forearm"
        return f"{side}_upper_arm"
    return None


def classify_leg_point(
    point: Vector,
    side: str,
    segments: dict[str, tuple[Vector, Vector, float]],
) -> str | None:
    if point_in_foot_box(point, side, segments):
        return f"{side}_foot"

    hip_z = rig.hip_plane_z_at(point, segments)
    if hip_z is None:
        return None
    height_scale = rig.body_height_scale(segments)
    if point.z > hip_z + max(0.010, 0.006 * height_scale):
        return None

    center_x = rig.body_center_x(segments)
    right_sign = rig.rig_side_sign(segments)
    side_factor = 1.0 if side == "right" else -1.0
    if side_factor * rig.signed_side_value(point, center_x, right_sign) < -0.010 * height_scale:
        return None

    knee_head, knee_tail, _knee_len = segments[f"knee_{side}"]
    ankle_head, ankle_tail, _ankle_len = segments[f"ankle_{side}"]
    thigh_width = max(0.145, 0.085 * height_scale)
    shin_width = max(0.110, 0.065 * height_scale)
    if point_in_limb_corridor(point, [(f"ankle_{side}", shin_width, 0.02, 0.05)], segments):
        return f"{side}_shin"
    if point_in_limb_corridor(point, [(f"knee_{side}", thigh_width, 0.05, 0.05)], segments):
        return f"{side}_thigh"

    if point.z <= knee_tail.z:
        if rig.point_to_segment_distance(point, ankle_head, ankle_tail) <= 1.35 * shin_width:
            return f"{side}_shin"
    elif rig.point_to_segment_distance(point, knee_head, knee_tail) <= 1.35 * thigh_width:
        return f"{side}_thigh"
    return None


def classify_vertex(
    point: Vector,
    topcodes: dict[int, Vector],
    segments: dict[str, tuple[Vector, Vector, float]],
) -> str:
    for side in ("right", "left"):
        arm_region = classify_arm_point(point, side, topcodes, segments)
        if arm_region is not None:
            return arm_region

    for side in ("right", "left"):
        leg_region = classify_leg_point(point, side, segments)
        if leg_region is not None:
            return leg_region

    return "torso"


def mesh_adjacency(mesh_object: bpy.types.Object, vertices: list[Vector]) -> list[list[tuple[int, float]]]:
    adjacency: list[dict[int, float]] = [dict() for _vertex in vertices]

    def add_edge(a: int, b: int) -> None:
        if a == b:
            return
        distance = (vertices[a] - vertices[b]).length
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


def aggregate_seed_regions(
    vertices: list[Vector],
    topcodes: dict[int, Vector],
    segments: dict[str, tuple[Vector, Vector, float]],
) -> dict[str, list[int]]:
    height_scale = rig.body_height_scale(segments)
    center_x = rig.body_center_x(segments)
    right_sign = rig.rig_side_sign(segments)
    spine = segments.get("spine")
    hip_z = spine[0].z if spine is not None else 0.0
    shoulder_z = spine[1].z if spine is not None else hip_z + height_scale
    seeds = {region: [] for region in AGGREGATE_REGIONS}

    for index, point in enumerate(vertices):
        lateral_abs = abs(rig.signed_side_value(point, center_x, right_sign))
        if (
            spine is not None
            and hip_z + 0.04 * height_scale <= point.z <= shoulder_z + 0.10 * height_scale
            and lateral_abs <= 0.24 * height_scale
            and rig.point_to_segment_distance(point, spine[0], spine[1]) <= 0.24 * height_scale
        ):
            seeds["torso"].append(index)

        for side in ("right", "left"):
            side_factor = 1.0 if side == "right" else -1.0
            lateral = side_factor * rig.signed_side_value(point, center_x, right_sign)
            if lateral <= max(0.025, 0.012 * height_scale):
                continue
            if point_in_hand_box(point, side, segments):
                seeds[f"{side}_arm"].append(index)
                continue
            if not rig.armpit_plane_allows_arm(point, side, topcodes, segments):
                continue
            arm_seed_radius = max(0.075, 0.040 * height_scale)
            arm_seed_bones = [f"elbow_{side}", f"wrist_{side}"]
            if point.z > hip_z + 0.28 * height_scale:
                arm_seed_bones.append(f"upper_arm_{side}")
            if any(
                bone_name in segments
                and rig.point_to_segment_distance(point, segments[bone_name][0], segments[bone_name][1])
                <= arm_seed_radius
                for bone_name in arm_seed_bones
            ):
                seeds[f"{side}_arm"].append(index)

        for side in ("right", "left"):
            side_factor = 1.0 if side == "right" else -1.0
            lateral = side_factor * rig.signed_side_value(point, center_x, right_sign)
            if lateral < max(0.020, 0.010 * height_scale):
                continue
            hip_plane_z = rig.hip_plane_z_at(point, segments)
            if hip_plane_z is None or point.z > hip_plane_z + 0.010 * height_scale:
                continue
            if point_in_foot_box(point, side, segments):
                seeds[f"{side}_leg"].append(index)
                continue
            leg_seed_radius = max(0.090, 0.050 * height_scale)
            if any(
                bone_name in segments
                and rig.point_to_segment_distance(point, segments[bone_name][0], segments[bone_name][1])
                <= leg_seed_radius
                for bone_name in (f"knee_{side}", f"ankle_{side}")
            ):
                seeds[f"{side}_leg"].append(index)

    # Supplement conservative seeds with the old local classifier. The Dijkstra
    # barriers still decide final growth, but these extra seeds prevent upper
    # arms/thighs from disappearing when the armpit/crotch barrier is strong.
    for index, point in enumerate(vertices):
        coarse_detail = classify_vertex(point, topcodes, segments)
        coarse_region = aggregate_region(coarse_detail)
        if coarse_region == "torso":
            seeds["torso"].append(index)
            continue
        side = "right" if coarse_region.startswith("right_") else "left"
        side_factor = 1.0 if side == "right" else -1.0
        side_value = side_factor * rig.signed_side_value(point, center_x, right_sign)
        if coarse_region.endswith("_arm") and side_value > max(0.020, 0.010 * height_scale):
            seeds[coarse_region].append(index)
        elif coarse_region.endswith("_leg") and side_value > -0.004 * height_scale:
            seeds[coarse_region].append(index)

    # Fallback to the old coarse classifier if a difficult mesh produces no
    # conservative seed for a region.
    missing = [region for region, region_seeds in seeds.items() if not region_seeds]
    if missing:
        coarse = [aggregate_region(classify_vertex(point, topcodes, segments)) for point in vertices]
        for region in missing:
            seeds[region] = [index for index, coarse_region in enumerate(coarse) if coarse_region == region]
    return seeds


def aggregate_growth_penalty(
    region: str,
    point_a: Vector,
    point_b: Vector,
    segments: dict[str, tuple[Vector, Vector, float]],
    topcodes: dict[int, Vector],
) -> float:
    midpoint = (point_a + point_b) * 0.5
    height_scale = rig.body_height_scale(segments)
    center_x = rig.body_center_x(segments)
    right_sign = rig.rig_side_sign(segments)
    spine = segments.get("spine")
    hip_z = spine[0].z if spine is not None else midpoint.z
    shoulder_z = spine[1].z if spine is not None else hip_z + height_scale
    penalty = 1.0

    if region.endswith("_arm"):
        side = "right" if region.startswith("right_") else "left"
        side_factor = 1.0 if side == "right" else -1.0
        lateral = side_factor * rig.signed_side_value(midpoint, center_x, right_sign)
        if lateral < max(0.000, 0.004 * height_scale):
            penalty *= 40.0
        if midpoint.z < hip_z + 0.10 * height_scale:
            penalty *= 30.0
        allow_a = rig.armpit_plane_allows_arm(point_a, side, topcodes, segments)
        allow_b = rig.armpit_plane_allows_arm(point_b, side, topcodes, segments)
        if allow_a != allow_b:
            penalty *= 80.0
        if not rig.armpit_plane_allows_arm(midpoint, side, topcodes, segments):
            penalty *= 20.0

    elif region.endswith("_leg"):
        side = "right" if region.startswith("right_") else "left"
        side_factor = 1.0 if side == "right" else -1.0
        side_a = side_factor * rig.signed_side_value(point_a, center_x, right_sign)
        side_b = side_factor * rig.signed_side_value(point_b, center_x, right_sign)
        side_mid = side_factor * rig.signed_side_value(midpoint, center_x, right_sign)
        if side_a * side_b < 0.0 and midpoint.z >= hip_z - 0.35 * height_scale:
            penalty *= 120.0
        if side_mid < -0.008 * height_scale:
            penalty *= 50.0
        hip_plane_z = rig.hip_plane_z_at(midpoint, segments)
        if hip_plane_z is not None and midpoint.z > hip_plane_z + 0.010 * height_scale:
            penalty *= 45.0

    else:
        hip_plane_z = rig.hip_plane_z_at(midpoint, segments)
        if hip_plane_z is not None and midpoint.z < hip_plane_z - 0.05 * height_scale:
            penalty *= 18.0
        if midpoint.z > shoulder_z + 0.18 * height_scale:
            penalty *= 5.0

    return penalty


def dijkstra_for_region(
    region: str,
    seeds: list[int],
    vertices: list[Vector],
    adjacency: list[list[tuple[int, float]]],
    segments: dict[str, tuple[Vector, Vector, float]],
    topcodes: dict[int, Vector],
) -> list[float]:
    distances = [float("inf")] * len(vertices)
    queue: list[tuple[float, int]] = []
    for seed in seeds:
        if 0 <= seed < len(vertices) and distances[seed] > 0.0:
            distances[seed] = 0.0
            heapq.heappush(queue, (0.0, seed))

    while queue:
        current_distance, vertex_index = heapq.heappop(queue)
        if current_distance != distances[vertex_index]:
            continue
        for neighbour, edge_length in adjacency[vertex_index]:
            penalty = aggregate_growth_penalty(
                region,
                vertices[vertex_index],
                vertices[neighbour],
                segments,
                topcodes,
            )
            candidate = current_distance + edge_length * penalty
            if candidate < distances[neighbour]:
                distances[neighbour] = candidate
                heapq.heappush(queue, (candidate, neighbour))
    return distances


def grow_aggregate_regions(
    mesh_object: bpy.types.Object,
    vertices: list[Vector],
    topcodes: dict[int, Vector],
    segments: dict[str, tuple[Vector, Vector, float]],
) -> list[str]:
    adjacency = mesh_adjacency(mesh_object, vertices)
    seeds = aggregate_seed_regions(vertices, topcodes, segments)
    distances = {
        region: dijkstra_for_region(region, region_seeds, vertices, adjacency, segments, topcodes)
        for region, region_seeds in seeds.items()
    }
    aggregate_regions = []
    for index in range(len(vertices)):
        aggregate_regions.append(min(distances, key=lambda region: distances[region][index]))
    return smooth_aggregate_regions(aggregate_regions, vertices, adjacency, segments)


def smooth_aggregate_regions(
    aggregate_regions: list[str],
    vertices: list[Vector],
    adjacency: list[list[tuple[int, float]]],
    segments: dict[str, tuple[Vector, Vector, float]],
) -> list[str]:
    height_scale = rig.body_height_scale(segments)
    center_x = rig.body_center_x(segments)
    right_sign = rig.rig_side_sign(segments)
    smoothed = aggregate_regions[:]

    for _iteration in range(2):
        updated = smoothed[:]
        for index, region in enumerate(smoothed):
            neighbours = [neighbour for neighbour, _distance in adjacency[index]]
            if len(neighbours) < 3:
                continue
            counts = Counter(smoothed[neighbour] for neighbour in neighbours)
            best_region, best_count = counts.most_common(1)[0]
            if best_region != region and best_count >= max(3, int(len(neighbours) * 0.65)):
                updated[index] = best_region
        smoothed = updated

    # Explicitly remove wrong-side leg islands near the crotch. This targets the
    # green-in-purple/purple-in-green artifacts visible in the debug screenshots.
    for index, point in enumerate(vertices):
        region = smoothed[index]
        if not region.endswith("_leg"):
            continue
        side = "right" if region.startswith("right_") else "left"
        side_factor = 1.0 if side == "right" else -1.0
        side_value = side_factor * rig.signed_side_value(point, center_x, right_sign)
        if side_value >= -0.004 * height_scale:
            continue
        opposite = "left_leg" if side == "right" else "right_leg"
        neighbour_counts = Counter(smoothed[neighbour] for neighbour, _distance in adjacency[index])
        smoothed[index] = opposite if neighbour_counts[opposite] >= neighbour_counts["torso"] else "torso"
    return smoothed


def detailed_region_from_aggregate(
    point: Vector,
    aggregate: str,
    topcodes: dict[int, Vector],
    segments: dict[str, tuple[Vector, Vector, float]],
) -> str:
    if aggregate == "torso":
        return "torso"
    if aggregate in ("right_arm", "left_arm"):
        side = "right" if aggregate == "right_arm" else "left"
        detailed = classify_arm_point(point, side, topcodes, segments)
        if detailed is not None:
            return detailed
        d_upper = min(
            rig.point_to_segment_distance(point, segments[f"upper_arm_{side}"][0], segments[f"upper_arm_{side}"][1]),
            rig.point_to_segment_distance(point, segments[f"elbow_{side}"][0], segments[f"elbow_{side}"][1]),
        )
        d_forearm = rig.point_to_segment_distance(point, segments[f"wrist_{side}"][0], segments[f"wrist_{side}"][1])
        return f"{side}_forearm" if d_forearm < d_upper else f"{side}_upper_arm"
    side = "right" if aggregate == "right_leg" else "left"
    detailed = classify_leg_point(point, side, segments)
    if detailed is not None:
        return detailed
    knee_tail = segments[f"knee_{side}"][1]
    return f"{side}_shin" if point.z <= knee_tail.z else f"{side}_thigh"


def assign_segmentation_groups(mesh_object: bpy.types.Object, regions: list[str]) -> None:
    all_indices = list(range(len(mesh_object.data.vertices)))
    group_names = [f"SEG_{region}" for region in DETAILED_REGIONS]
    group_names.extend(f"SEG_{region}" for region in AGGREGATE_REGIONS)
    groups = {}
    for group_name in group_names:
        group = mesh_object.vertex_groups.get(group_name)
        if group is None:
            group = mesh_object.vertex_groups.new(name=group_name)
        else:
            group.remove(all_indices)
        groups[group_name] = group

    for vertex_index, region in enumerate(regions):
        groups[f"SEG_{region}"].add([vertex_index], 1.0, "REPLACE")
        groups[f"SEG_{aggregate_region(region)}"].add([vertex_index], 1.0, "REPLACE")


def assign_region_materials(mesh_object: bpy.types.Object, regions: list[str]) -> None:
    mesh_object.data.materials.clear()
    material_index = {}
    for region in DETAILED_REGIONS:
        material = bpy.data.materials.new(f"SEG_MAT_{region}")
        material.diffuse_color = REGION_COLORS[region]
        mesh_object.data.materials.append(material)
        material_index[region] = len(mesh_object.data.materials) - 1

    for polygon in mesh_object.data.polygons:
        counts = Counter(regions[index] for index in polygon.vertices)
        region = counts.most_common(1)[0][0]
        polygon.material_index = material_index[region]


def get_debug_material(name: str, color: tuple[float, float, float, float]) -> bpy.types.Material:
    material = bpy.data.materials.get(name)
    if material is None:
        material = bpy.data.materials.new(name)
    material.diffuse_color = color
    return material


def add_debug_sphere(name: str, location: Vector, radius: float, material_name: str) -> None:
    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=12,
        ring_count=6,
        radius=radius,
        location=location,
    )
    sphere = bpy.context.object
    sphere.name = name
    sphere.data.name = f"{name}_Mesh"
    sphere.data.materials.append(get_debug_material(f"DBG_{material_name}", DEBUG_COLORS[material_name]))


def add_debug_line(name: str, start: Vector, end: Vector, material_name: str) -> None:
    curve = bpy.data.curves.new(name, type="CURVE")
    curve.dimensions = "3D"
    curve.resolution_u = 1
    curve.bevel_depth = 0.004
    curve.bevel_resolution = 1
    spline = curve.splines.new("POLY")
    spline.points.add(1)
    spline.points[0].co = (start.x, start.y, start.z, 1.0)
    spline.points[1].co = (end.x, end.y, end.z, 1.0)
    obj = bpy.data.objects.new(name, curve)
    bpy.context.collection.objects.link(obj)
    obj.data.materials.append(get_debug_material(f"DBG_{material_name}", DEBUG_COLORS[material_name]))


def add_armpit_debug_objects(
    topcodes: dict[int, Vector],
    landmarks: dict[str, Vector],
    segments: dict[str, tuple[Vector, Vector, float]],
    armpit_cuts: dict[str, dict[str, object]] | None = None,
) -> None:
    height_scale = rig.body_height_scale(segments)
    topcode_radius = max(0.012, 0.006 * height_scale)
    projection_radius = max(0.018, 0.009 * height_scale)
    for side, codes in armpit_topcode_specs().items():
        missing = [code for code in codes.values() if code not in topcodes]
        if missing or f"upper_arm_{side}" not in landmarks:
            continue
        shoulder = topcodes[codes["shoulder"]]
        front = topcodes[codes["front"]]
        back = topcodes[codes["back"]]
        midpoint = (front + back) * 0.5
        projection = landmarks[f"upper_arm_{side}"]
        add_debug_sphere(f"DBG_{side}_shoulder_TC{codes['shoulder']}", shoulder, topcode_radius, "armpit_topcode")
        add_debug_sphere(f"DBG_{side}_armpit_front_TC{codes['front']}", front, topcode_radius, "armpit_topcode")
        add_debug_sphere(f"DBG_{side}_armpit_back_TC{codes['back']}", back, topcode_radius, "armpit_topcode")
        add_debug_sphere(f"DBG_{side}_armpit_midpoint", midpoint, topcode_radius, "armpit_midpoint")
        add_debug_sphere(f"DBG_{side}_upper_arm_projection", projection, projection_radius, "upper_arm_projection")
        add_debug_line(f"DBG_{side}_armpit_front_back", front, back, "projection_line")
        add_debug_line(f"DBG_{side}_armpit_midpoint_to_projection", midpoint, projection, "projection_line")
        add_debug_line(f"DBG_{side}_shoulder_to_projection", shoulder, projection, "projection_line")
        cut = armpit_cuts.get(side) if armpit_cuts is not None else None
        if cut is not None:
            cut_mid = cut["midpoint"] + cut["outward"] * float(cut["cut"])
            half_width = float(cut["band_half_width"])
            cut_start = cut_mid - cut["front_back"] * half_width
            cut_end = cut_mid + cut["front_back"] * half_width
            add_debug_sphere(f"DBG_{side}_armpit_cut_midpoint", cut_mid, projection_radius, "armpit_cut")
            add_debug_line(f"DBG_{side}_armpit_cut_line", cut_start, cut_end, "armpit_cut")


def add_segmentation_boundary_edges(
    mesh_object: bpy.types.Object,
    regions: list[str],
    boundary_name: str = "DBG_segmentation_boundaries",
) -> None:
    mesh = mesh_object.data
    edge_keys: set[tuple[int, int]] = set()
    for polygon in mesh.polygons:
        indices = list(polygon.vertices)
        for index, vertex_index in enumerate(indices):
            other = indices[(index + 1) % len(indices)]
            if regions[vertex_index] == regions[other]:
                continue
            edge_keys.add(tuple(sorted((vertex_index, other))))
    if not edge_keys:
        return

    matrix = mesh_object.matrix_world
    curve = bpy.data.curves.new(boundary_name, type="CURVE")
    curve.dimensions = "3D"
    curve.resolution_u = 1
    curve.bevel_depth = 0.0025
    curve.bevel_resolution = 0
    for a, b in sorted(edge_keys):
        start = matrix @ mesh.vertices[a].co
        end = matrix @ mesh.vertices[b].co
        spline = curve.splines.new("POLY")
        spline.points.add(1)
        spline.points[0].co = (start.x, start.y, start.z, 1.0)
        spline.points[1].co = (end.x, end.y, end.z, 1.0)
    obj = bpy.data.objects.new(boundary_name, curve)
    bpy.context.collection.objects.link(obj)
    obj.data.materials.append(get_debug_material("DBG_segmentation_boundary", DEBUG_COLORS["segmentation_boundary"]))


def remove_blender_backup_files(output_dir: Path, stem: str) -> None:
    for backup_path in output_dir.glob(f"{stem}_segmentation.blend[0-9]*"):
        if backup_path.name.endswith(".blend"):
            continue
        backup_path.unlink(missing_ok=True)


def process_avatar(obj_path: Path, output_dir: Path, method: str) -> dict[str, str]:
    rig.clear_scene()
    markers = rig.parse_obj_topcodes(obj_path)
    mesh_object = rig.import_obj(obj_path)
    mesh_object.name = obj_path.stem
    mesh_object.data.name = f"{obj_path.stem}_SegmentationMesh"

    vertices = rig.mesh_vertices_world(mesh_object)
    bvh = rig.build_bvh(mesh_object)
    topcodes = rig.topcodes_from_markers(markers, vertices)
    landmarks = rig.derive_landmarks(vertices, bvh, topcodes)
    segments = make_segments_from_landmarks(landmarks)
    armpit_cuts = estimate_armpit_cuts(vertices, topcodes, landmarks, segments)

    if method == "proxy":
        regions = [classify_vertex_proxy(point, topcodes, segments, armpit_cuts) for point in vertices]
    elif method == "grow":
        aggregate_regions = grow_aggregate_regions(mesh_object, vertices, topcodes, segments)
        regions = [
            detailed_region_from_aggregate(point, aggregate_regions[index], topcodes, segments)
            for index, point in enumerate(vertices)
        ]
    else:
        regions = [classify_vertex(point, topcodes, segments) for point in vertices]
    assign_segmentation_groups(mesh_object, regions)
    assign_region_materials(mesh_object, regions)
    add_armpit_debug_objects(topcodes, landmarks, segments, armpit_cuts)
    add_segmentation_boundary_edges(mesh_object, regions)
    rig.attach_topcodes(mesh_object, topcodes)

    output_dir.mkdir(parents=True, exist_ok=True)
    blend_path = output_dir / f"{obj_path.stem}_segmentation.blend"
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))
    remove_blender_backup_files(output_dir, obj_path.stem)

    counts = Counter(regions)
    return {
        "avatar": obj_path.name,
        "status": "ok",
        "topcodes_found": str(len(markers)),
        "vertices": str(len(vertices)),
        "method": method,
        "output_path": str(blend_path),
        **{f"count_{region}": str(counts.get(region, 0)) for region in DETAILED_REGIONS},
    }


def error_row(obj_path: Path, message: str) -> dict[str, str]:
    row = {
        "avatar": obj_path.name,
        "status": "error",
        "topcodes_found": "",
        "vertices": "",
        "method": "",
        "output_path": "",
    }
    row.update({f"count_{region}": "" for region in DETAILED_REGIONS})
    row["warnings"] = message
    return row


def write_report(report_path: Path, rows: list[dict[str, str]]) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["avatar", "status", "topcodes_found", "vertices", "method", "output_path"]
    fields.extend(f"count_{region}" for region in DETAILED_REGIONS)
    fields.append("warnings")
    with report_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    args = parse_args()
    input_dir = args.input_dir.resolve()
    output_dir = args.output_dir.resolve()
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
        print(f"[seg] Processing {obj_path.name}")
        try:
            row = process_avatar(obj_path, output_dir, args.method)
            row["warnings"] = ""
            print(f"[seg] Saved {row['output_path']}")
        except Exception as exc:  # noqa: BLE001
            row = error_row(obj_path, str(exc))
            print(f"[seg] Failed {obj_path.name}: {exc}")
        rows.append(row)

    write_report(report_path, rows)
    print(f"[seg] Wrote report: {report_path}")
    return 1 if any(row["status"] != "ok" for row in rows) else 0


if __name__ == "__main__":
    raise SystemExit(main())
