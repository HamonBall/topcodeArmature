# Avatar Preparation Instructions

This project prepares topcode-annotated 3D avatar OBJ files for prediction/VF
use. The detailed avatar-preparation specification is in:

```text
3D_avatar_prep_for_pred_VF_V1.docx
```

The key technical content from that document is copied below so this file can
remain useful if the Word document is removed for privacy reasons.

## Requirements

- Blender must be installed. The batch files currently search common Blender
  install paths, including Blender 5.1.
- Source avatars must be OBJ files with `# topcode_marker <id>` comments.
- The required topcodes are defined in `pipeline_config.py`.
- No separate Python install is required for normal runs; validation and
  processing run through Blender's embedded Python.
- Input avatars are expected to be B2-pose avatars.
- Input avatars are expected to be scaled 1:1 against reality, with units in
  meters.
- Input avatars are expected to be Z-up.
- Input avatars are expected to face negative Y.
- Input avatars are expected to have their gravity center over the X/Y origin
  near `(0, 0)`.

## Source OBJ Topcode Format

Topcode markers are stored as OBJ comments immediately before the vertex they
mark:

```obj
# topcode_marker <topcode>
v x y z
```

`<topcode>` is a 1-3 digit integer. The pipeline preserves these comments in
the final aligned OBJ export.

## Required Skeleton Landmarks

The skeleton is generated from anthropometric topcodes. The current required
topcodes are:

```text
10   Crc
14   CrotchBc
61   ShldrRi
79   ShldrLe
87   UpperArmRi_A / FoldFrRi
91   UpperArmRi_B / FoldBcRi
93   UpperArmLe_A / FoldFrLe
103  UpperArmLe_B / FoldBcLe
107  ElbRi
109  ElbLe
115  WrPRi
117  WrPLe
185  KnCRi
199  KnCLe
203  OutAnkRi
205  OutAnkLe
```

The intended landmark construction rules are:

```text
Shoulder
  Use TC61 for right shoulder and TC79 for left shoulder.

Upper Arm
  Right: midpoint between TC87 and TC91.
  Left: midpoint between TC93 and TC103.
  Original specification projects this midpoint outward in the X direction to
  find the outer upper-arm position. For deformation stability, this pipeline
  moves the derived point toward a local mesh cross-section center before
  creating the armature.

Elbow
  Use TC107 for right elbow and TC109 for left elbow.

Wrist
  Use TC115 for right wrist and TC117 for left wrist.

Hand
  Use the wrist point and find the most distant local hand point in the lateral
  X direction. The hand landmark is halfway between the wrist and that point.

Hip
  Use TC10 and TC14. First find the midpoint between them. From that midpoint,
  derive right and left hip points toward the lateral X directions. For
  deformation stability, this pipeline pulls hip side points inward from the
  skin surface before creating bones.

Knee
  Use TC185 for right knee and TC199 for left knee.

Ankle
  Use TC203 for right outer ankle and TC205 for left outer ankle. Create a cut
  through the Z coordinate of the outer ankle point and find the front ankle
  surface point.

Foot
  Vertically project the derived ankle point to the floor:
  x = ankle.x, y = ankle.y, z = 0.
```

## Armature Requirements

The generated armature must:

- Be generated in batch mode without manual UI steps.
- Be parented to the mesh and ready for posing.
- Have matching left/right limb hierarchies.
- Use consistent bone names across all avatars.
- Preserve topcode markers for later OBJ export.
- Produce one `.blend` file per input OBJ.

The current generated bones are:

```text
spine
hip_right, knee_right, ankle_right, foot_right
hip_left, knee_left, ankle_left, foot_left
shoulder_right, upper_arm_right, elbow_right, wrist_right, hand_right
shoulder_left, upper_arm_left, elbow_left, wrist_left, hand_left
```

## Alignment Requirements

The alignment stage uses a reference, also called an etalon skeleton, and aligns
other avatars to it.

The system expects:

- A source armature.
- A target/reference armature.
- Matching bone names between source and target.
- Meshes that still contain topcode metadata from the skeleton stage.
- Valid arm and leg chains on both armatures.

The output should include:

- Retargeted/aligned `.blend` files.
- Aligned OBJ files.
- Preserved topcode markers in the exported OBJ.
- Alignment metrics for fast review.

The metrics should include:

```text
joint position error
bone direction delta
end-effector distance
normalized distance metrics for comparing different body sizes
```

## Future Reduced Mesh Step

The original specification includes a later reduced-mesh stage, described as a
common structural mesh or "spiderman costume". That stage is not implemented in
this local pipeline yet.

The intended future requirement is:

- Use a structurally identical mesh for all avatars.
- Retain avatar geometry as much as possible.
- Retain landmarks/topcodes.
- Support prediction workflows that require consistent mesh topology.

## Folder Layout

```text
input/
  Source OBJ avatars. Do not put generated files here.

output/armature_smooth/
  Generated rigged .blend files from skeleton2.py.

output/armature_aligned_smooth/
  Generated aligned .blend files from batch_align_avatars.py.

output/output_smooth/
  Generated aligned OBJ files and alignment_metrics.csv.

logs/
  Timestamped console logs from validation, skeleton creation, alignment, and
  full pipeline runs.
```

Generated files live under `output/`. The pipeline uses fixed output folders,
not timestamped per-run output folders.

## Standard Run

Run the full pipeline:

```bat
run_full_pipeline.bat
```

This performs:

```text
input/*.obj
  -> run_validate.bat
  -> run_skeletons.bat
  -> output/armature_smooth/*.blend
  -> run_align.bat
  -> output/armature_aligned_smooth/*.blend
  -> output/output_smooth/*.obj
```

The default reference avatar is:

```text
1039A.blend
```

To use a different reference blend from `output/armature_smooth/`:

```bat
run_full_pipeline.bat YourReference.blend
run_align.bat YourReference.blend
```

## Recommended Development Workflow

When changing skeleton or weighting logic:

1. Run validation:

   ```bat
   run_validate.bat
   ```

2. Regenerate only skeletons:

   ```bat
   run_skeletons.bat
   ```

3. Open one or two generated blends from `output/armature_smooth/` in Blender
   and inspect the armature placement, vertex groups, and deformation behavior.

4. If skeletons look correct, run alignment:

   ```bat
   run_align.bat
   ```

5. Review:

   ```text
   output/armature_smooth/skeleton_report.csv
   output/output_smooth/alignment_metrics.csv
   logs/skeletons_*.txt
   logs/align_*.txt
   ```

Use `run_full_pipeline.bat` after individual stages are behaving correctly.

## Topcode Pose Matching

To move generated rigs toward the same general limb pose as sample avatar
`1039A.obj`, run:

```bat
scripts\run_pose_match_topcodes.bat
```

To use another sample avatar from `input\`, pass its filename or stem:

```bat
scripts\run_pose_match_topcodes.bat 1007A.obj
```

This stage reads source OBJ topcodes, derives the same landmarks as
`skeleton.py`, compares limb directions in a body-relative frame, then also
uses arm/leg chain targets so elbows, hands, knees, and feet move toward the
same relative locations as the sample. It applies only a partial correction to
the rigged `.blend` files from `output\armature_weights`. It does not copy
metric joint positions from the sample, so body proportions remain
avatar-specific.

Outputs:

```text
output/pose_matched/
  Posed .blend files and pose_match_metrics.csv.

output/pose_matched_obj/
  Posed OBJ exports.
```

The main tuning values live in `scripts\run_pose_match_topcodes.bat`:

```text
--strength 0.65       Partial match amount. 0 keeps original pose; 1 copies angles.
--chain-target-strength 0.45
                      Extra pull toward sample joint/end-effector locations.
--max-angle-deg 35    Safety cap for any one bone rotation.
```

## Outputs To Check

Skeleton creation report:

```text
output/armature_smooth/skeleton_report.csv
```

This records per-avatar status, vertex counts, topcode counts, bone counts,
weight method, weighted vertex counts, average influences, output path, and
warnings.

Alignment metrics:

```text
output/output_smooth/alignment_metrics.csv
```

This includes the reference row, raw alignment metrics, normalized metrics, and
warnings.

## Cleaning Generated Files

To remove generated outputs and logs:

```bat
clean_outputs.bat
```

This keeps source files and scripts, but removes generated subfolders under
`output/` and the root `logs/` folder.

## Important Notes

- Keep original OBJ files in `input/`.
- Do not manually edit generated `.blend` or `.obj` files unless you are doing
  inspection only; rerunning the pipeline may overwrite them.
- If logs contain strange characters, check that scripts use ASCII-only
  user-facing print output.
- Material `.mtl` files are not required for this workflow.
- For anatomical landmark definitions and the intended preparation rules, refer
  back to `3D_avatar_prep_for_pred_VF_V1.docx`.
