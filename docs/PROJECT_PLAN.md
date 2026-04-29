Project Plan
============

Goal: turn `input/*.obj` avatars into consistently rigged Blender files that
can be posed like dolls, then later align all avatars into a shared sample pose
with an easy batch command.

Stage 1: Topcode Skeleton Accuracy
-----------------------------------

Status: mostly complete.

Objective:

```text
OBJ topcode markers -> skeleton joints exactly at intended anatomical points
```

Requirements:

- Skeleton joints land on correct topcode-derived positions.
- Hips, shoulders, elbows, wrists, knees, ankles, feet, hands are stable across body types.
- Right/left sides are not swapped.
- Avatar orientation is consistent in Blender.
- Output `.blend` and `.obj` files are created cleanly without `.blend1/.blend2`.

Current checkpoint tags:

```text
step-1-complete
step-1-5
step-1-6
```

Stage 2: Doll-Like Rig Control
------------------------------

Status: active problem.

Objective:

```text
skeleton + avatar mesh -> connected human-like rig
```

Requirements:

- Moving shoulder moves upper arm, elbow, wrist, and hand together.
- Moving hip moves thigh, knee, ankle, and foot together.
- Limbs should not split in the middle.
- Right arm should not affect left arm.
- Right leg should not affect left leg.
- Torso/face should not get pulled by arm bones.
- Hands/fingers should not snap back to original position.
- Inner thighs/armpits/crotch must separate cleanly enough for posing.

Main technical direction:

```text
Boja SMPL fit -> cached .npz -> transfer SMPL skin weights -> original avatar mesh
```

Boja is not the final skeleton. It is a helper body used to copy better human
skin weights.

Immediate work for Stage 2:

1. Refit test avatars with corrected left/right mapping.
2. Run fit quality check.
3. Generate SMPL-weighted Blender rigs.
4. Test pose mode on arms and legs.
5. If tearing remains, debug weight assignment per vertex group, not skeleton placement.
6. Add a weight-inspection/debug script to show which bones control bad mesh regions.
7. Fix side isolation so right-side vertices cannot receive left-side limb weights unless near torso center.
8. Fix torso/face exclusion so arm bones cannot own torso/head vertices.
9. Improve crotch/armpit separation with region masks, not just nearest SMPL surface.

Stage 3: Pose Transfer / Avatar Alignment
-----------------------------------------

Status: future stage.

Objective:

```text
rigged avatar -> automatically moved into same pose as sample avatar
```

Requirements:

- Use one sample/reference pose.
- Apply matching bone rotations to every processed avatar.
- Preserve body proportions.
- Avoid mesh tearing during pose.
- Export posed result consistently.

Likely implementation:

```text
sample.blend pose
  -> read armature bone transforms
  -> apply same normalized rotations to target armature
  -> save posed .blend/.obj
```

This should only start after Stage 2 deformation is reliable. Otherwise the
script will correctly move bones but still produce bad deformations.

Stage 4: Easy Colleague Execution
---------------------------------

Status: final packaging stage.

Objective:

```text
one or two simple commands, no manual path hunting
```

Target user flow:

```bat
process_all_avatars.bat
```

or:

```bat
run_pipeline.bat
```

Expected behavior:

- Finds all OBJ files in `input\`.
- Runs SMPL fitting only when cached `.npz` is missing.
- Checks fit quality.
- Creates Blender rigs.
- Optionally applies sample pose.
- Writes outputs into clear folders.
- Writes one CSV report with success/failure per avatar.
- Does not require colleagues to know Boja, Blender paths, Python paths, or cache folders.

Clean Final Pipeline
--------------------

Target structure:

```text
input/*.obj
  -> fit SMPL cache if needed
  -> create topcode skeleton
  -> transfer stable weights
  -> save rigged doll-like .blend
  -> apply sample pose later
  -> export final aligned avatar
```

Target commands:

```bat
setup_once.bat
process_all_avatars.bat
```
