# FUSE 2.05 — Alex's modified version (`alex-mods` branch)

This branch is upstream [lrcfmd/FUSE-stable](https://github.com/lrcfmd/FUSE-stable) (commit `3277554`) plus:

- **fuse205 changes:** MACE calculator (`run_mace.py`, plus a cached variant `run_mace-cached.py`), and edits to `run_fuse.py`, `run_multiple_calculators.py`, `run_orb.py` and `structure_generators.py`
- **fuse202 changes:** local edits to the older 2.02 version (most people won't need these)
- **Conda env exports:** `environment*.yml`, in this folder
- **Helper scripts:** `alex-scripts/`, for setting up, continuing and collecting runs in bulk (optional, see below)

---

## 1. Setup (one-off)

### Clone

```bash
cd ~/APPS
git clone https://github.com/Alex11699/FUSE-stable.git FUSE-stable
cd FUSE-stable
git switch alex-mods
```

### Unzip the data folders

These are tracked as zips and are needed for every FUSE run:

```bash
cd fuse_v2
unzip SPP_light.zip           # -> fuse_v2/SPP/
unzip gnboss_template.zip     # -> fuse_v2/gnboss_template/
cd ..
```

### Create the conda envs

```bash
conda env create -n FUSE_205 -f fuse_v2/fuse205/environment.yml
conda env create -n gnboss   -f fuse_v2/fuse205/environment-gnboss.yml
```

- If conda stops with a terms-of-service prompt for the Anaconda channels, run `conda tos accept` and retry.
- The install pulls in torch built for CUDA 12.8, plus the NVIDIA libraries. It's large and slow, so run it somewhere you won't get logged out.
- If the full export won't resolve (for example on a different machine), use the `*.min.yml` files. They list only the top-level packages, and you may then need to install torch to match your CUDA version.

### Install FUSE into the env

```bash
conda activate FUSE_205
cd fuse_v2/fuse205
pip install .
cd -
```

Check it worked:

```bash
python -c "import fuse205, mace, chgnet, torch; print('ok', torch.__version__, torch.version.cuda)"
```

On a GPU node, `python -c "import torch; print(torch.cuda.is_available())"` should print `True`.

> **If you edit the FUSE source:** re-run `pip install .` after every change, because FUSE runs from the installed copy, not from the repo. If you delete or rename a file, run `rm -rf build fuse205.egg-info` first. Otherwise the old file stays in the install.

---

## 2. Running FUSE (manual workflow, recommended to start with)

Each run lives in its own directory, which starts with just two files:

```
my-run/
├── mlgen_mace_input.py   # FUSE input + environment config
└── submit_FUSE           # Slurm script
```

Copy both from `fuse_v2/fuse205/alex-scripts/` as templates.

### Edit `mlgen_mace_input.py`

Change the paths at the top to your own:

| Variable | Set to |
|---|---|
| `VASP_PP_PATH` | the group's POTCAR copy, or your own |
| `CONDA` | `<your miniconda>/bin/conda` |
| `GNBOSS` | `<your miniconda>/envs/gnboss` |
| `GNBOSS_TEMP` | `<your clone>/fuse_v2/gnboss_template` |
| `SPP_PATH` | `<your clone>/fuse_v2/SPP/` |

Check the MACE model path too, and make sure it points to a file you can read. Then set the composition and search settings for the run.

### Edit `submit_FUSE`

- Change the `source .../miniconda3/etc/profile.d/conda.sh` line to your own miniconda.
- Check the `conda activate` line matches your env name (`FUSE_205`).
- The account (`su007-bk-gpu`) and partition (`gpu`) are shared group settings, so leave them. Choose the GPU type with the `--gres` lines (A100 by default, L40 commented out).

### Submit

```bash
cd my-run
sbatch submit_FUSE
```

### Outputs

A finished run directory contains, among other things:

- `global_minimum.cif`: the lowest-energy structure found
- `log_file.csv`, `output.txt`: progress and energies
- `restart/`, `backup/`, `*.p`: state needed to continue the run
- `bondtable.npz`: FUSE generates this itself at the start of the run, so you don't need to supply it

---

## 3. Helper scripts (`alex-scripts/`), optional

These automate the manual steps above when you're running many compositions. Run them with the `FUSE_205` env active, since they need `ase` and `spglib`. Each script has its usage in the header comment.

**Day-to-day:**

| Script | What it does |
|---|---|
| `fuse_setup_runs.sh <composition> [source_dir] [--short] [--registry <csv>]` | Sets up and submits runs for a composition in bulk, with the standard directory layout per search method (`pso`, `rand`, `tpe`, ...) |
| `fuse_cont_run.sh [--dry-run]` | Sets up and submits a continuation of a completed run. Run it from inside the run directory |
| `fuse_RUNX_cont.sh` | Archives the current calculation into the next free `RUN<n>/` and resets the directory |
| `fuse_clean_dir.sh` | Clears out a failed run directory, back to the input files. It asks before deleting |
| `fuse_analysis.sh` | Collects energies and space groups from every `global_minimum.cif` under the current directory |

**Registry** (a CSV of every run: composition, method, status, Slurm ID, energy, space group, time):

| Script | What it does |
|---|---|
| `fuse_build_registry.py <root_dir> <out.csv>` | Scans the run directories and builds the registry from scratch |
| `fuse_update_registry.py <registry.csv> <root_dir>` | Updates rows marked `running` and fills in results for completed runs |
| `fuse_collect_structs.py <registry.csv> [root_dir]` | Gathers all `global_minimum.cif` files and renames them consistently using the registry |

**One-off migration** (used to convert older, manually organised runs to the structured layout; you can ignore these):
`fuse_rename_dirs.py`, `fuse_run_renumber.sh`, `fuse_assign_unified_labels.py`

---

## 4. Getting updates

```bash
cd ~/APPS/FUSE-stable
git pull
conda activate FUSE_205 && cd fuse_v2/fuse205 && pip install . && cd -
```

Questions → Alex.
