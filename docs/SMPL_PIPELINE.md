# SMPL Preprocessing Stage

This project should use SMPL as a preprocessing stage before `skeleton.py`.

Current staged flow:

```text
input/*.obj
  -> Boja SMPL fit
  -> output/smpl_fit_cache/<avatar>.npz
  -> skeleton.py --input-dir input --weight-method auto
  -> output/armature_smpl_weights/*.blend
```

The important artifact is the cached `.npz` fit. The exported Boja OBJ files are
useful for visual inspection, but the current rigging pipeline transfers SMPL
weights from the cached `.npz` back onto the original avatar OBJ.

Run the 50-iteration batch:

```bat
run_boja_batch_50.bat
```

This stages these source avatars from `input/` into
`output/boja_batch_50_input/`, runs Boja, writes exported inspection OBJs to
`output/boja_batch_50_output/`, and stores reusable fits in
`output/smpl_fit_cache/`.

After fitting, check landmark quality:

```bat
".venv-boja\Scripts\python.exe" "scripts\check_smpl_fit_quality.py"
```

Then build Blender rigs using SMPL-transferred weights:

```bat
run_skeleton_smpl_weights.bat
```

## Current Backend

`smpl_repair.py` currently supports:

- `passthrough`: copies OBJ files into `output/smpl_repaired/`.
- `external`: runs an external fitting command that must write a repaired OBJ.
- `boja`: wraps a local `DavidBoja/SMPL-Fitting` checkout with separate fit
  and export command templates.

The passthrough backend exists so the pipeline folder structure, reporting, and
topcode handling can be tested before installing licensed SMPL model files and
fitting dependencies.

Run the passthrough stage:

```bat
run_smpl_repair.bat
```

Then run skeleton generation on the repaired folder:

```bat
"C:\Program Files\Blender Foundation\Blender 5.1\blender.exe" --background --python "C:\Users\ulykbek.yerbolat\OneDrive - SIA DIVI Grupa\Desktop\armature\skeleton.py" -- --input-dir "C:\Users\ulykbek.yerbolat\OneDrive - SIA DIVI Grupa\Desktop\armature\output\smpl_repaired"
```

## External Fitter Contract

When a real SMPL fitter is available, connect it like this:

```bat
python smpl_repair.py --backend external --transfer-topcodes --external-command "python fit_smpl.py --input {input} --output {output}"
```

The external command must:

- read `{input}` as an OBJ scan
- write `{output}` as a repaired OBJ mesh
- leave coordinate orientation compatible with the input scan

If the external fitter does not preserve topcode comments, use
`--transfer-topcodes`. The script will project source topcode positions onto the
nearest vertices of the repaired OBJ and reinsert `# topcode_marker <id>`
comments before those vertices.

## Boja SMPL-Fitting Backend

The Boja backend is the first concrete SMPL integration target. It assumes the
repo is checked out locally, for example:

```text
third_party/
  SMPL-Fitting/
```

That checkout still needs its own dependencies and licensed model files:

- `SMPL_MALE.pkl`, `SMPL_FEMALE.pkl`, `SMPL_NEUTRAL.pkl`
- `gmm_08.pkl` pose prior
- the repo submodules and Python/PyTorch dependencies

The local `smpl/` folder currently contains the official SMPL webuser package
with these model files:

```text
smpl/models/basicmodel_m_lbs_10_207_0_v1.1.0.pkl
smpl/models/basicmodel_f_lbs_10_207_0_v1.1.0.pkl
smpl/models/basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl
```

Most fitting code expects the same files renamed or copied as:

```text
SMPL_MALE.pkl     <- basicmodel_m_lbs_10_207_0_v1.1.0.pkl
SMPL_FEMALE.pkl   <- basicmodel_f_lbs_10_207_0_v1.1.0.pkl
SMPL_NEUTRAL.pkl  <- basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl
```

Keep those files local only. They are ignored by git.

After cloning `DavidBoja/SMPL-Fitting`, run:

```bat
scripts\setup_boja_smpl_models.bat
```

This creates Boja-style filenames under the path expected by the Boja README:

```text
third_party/SMPL-Fitting/data/body_models/smpl/
  SMPL_MALE.pkl
  SMPL_FEMALE.pkl
  SMPL_NEUTRAL.pkl
```

Boja expects the pose prior here:

```text
third_party/SMPL-Fitting/data/prior/gmm_08.pkl
```

The current checkout already contains this file. `setup_boja_smpl_models.bat`
checks that folder.

The wrapper command for all input avatars is:

```bat
run_smpl_repair_boja.bat
```

The preferred focused test command is:

```bat
run_boja_batch_50.bat
```

Use a dedicated Python/conda environment for Boja. If it is not the default
`python`, set it before running:

```bat
set BOJA_PYTHON=C:\path\to\env\python.exe
run_smpl_repair_boja.bat
```

`scripts\run_smpl_repair_boja.bat` now does three things:

- patches `third_party/SMPL-Fitting/configs/config.yaml` for local Windows
  paths, no visualization, no pause, and topcode-derived SMPL landmark names
- runs Boja `fit_body_model.py onto_scan`
- exports the newest Boja `.npz` fit result to OBJ using `scripts\export_boja_fit_obj.py`

Placeholders available to Boja command templates:

```text
{python}     Python executable running this pipeline
{input}      source OBJ
{landmarks}  generated Boja-compatible landmark JSON
{fit_dir}    per-avatar scratch/result folder
{boja_repo}  local Boja checkout path
{output}     repaired OBJ path expected by this project
```

## Current Limitation

Boja's upstream code calls `.cuda()`, so it expects a CUDA-capable PyTorch
environment unless the Boja repo is patched for CPU. If the run fails at import
time, install the dependencies from `third_party/SMPL-Fitting/docker/requirements.txt`
into the `BOJA_PYTHON` environment first.
