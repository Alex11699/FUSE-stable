# FUSE 2.05 — Alex's modified version (`alex-mods` branch)

This branch is upstream [lrcfmd/FUSE-stable](https://github.com/lrcfmd/FUSE-stable) (commit `3277554`) plus:

- **fuse205 changes:** MACE calculator (`run_mace.py`, plus a cached variant `run_mace-cached.py`), and edits to `run_fuse.py`, `run_multiple_calculators.py`, `run_orb.py` and `structure_generators.py`
- **fuse202 changes:** local edits to the older 2.02 version (most people won't need these)
- **Conda env exports:** `environment*.yml`, in this folder
- **Helper scripts:** `alex-scripts/`, for setting up, continuing and collecting runs in bulk (optional, see below)

## What changed in December 2026 (read this if you set up before then)

1. **Reinstall as editable:** `pip uninstall -y fuse205 && pip install -e .` in `fuse_v2/fuse205` (see section 1). From then on `git pull` is all an update needs, and `submit_FUSE` can find `alex-scripts/` (it needs this to convert each finished run's pickles).
2. **Use L40s, 8 CPUs:** FUSE leaves the GPU mostly idle (10–28% busy), so an L40 runs it as fast as an A100 and queues much sooner. Copy the new `submit_FUSE`: it asks for 8 CPUs and limits threads to 8; with 42 threads, relaxations were ~1.7× slower.
3. **Mind `max_atoms`:** basin hopping runs in the largest whole number of formula units that fits, so `max_atoms=100` means ~84-atom cells for every step, which is slow. ~60 (3–4 formula units) is the efficient choice for exploratory runs.
4. **Stack runs:** with the helper scripts, `--stack 4` runs 4 runs in one GPU job (~2× throughput per GPU hour; Sulis documents this kind of GPU sharing).
5. **Pickles:** structure pickles no longer include the MACE model (were ~80 MB each, now ~1–25 KB). Finished runs convert them to `.res` automatically (`fuseall_res/`) and keep them, so a run can be extended later.
6. **Collapse guard and failed relaxations:** relaxations that don't converge now count as failed, so a MACE runaway can't become the global minimum; atoms closer than 1.0 Å count as failed too; O–O pairs of 1.0–1.6 Å are kept and noted. See below.
7. **Smaller fixes:** no per-step trajectory file (`FUSE_WRITE_TRAJ=1` to turn it back on), correct force checks in `run_mace.py`, failed pool relaxations stay out of the ranking.

Quick efficient setup with the helper scripts (from the folder that will hold the runs):
```bash
S=<path to>/FUSE-stable/fuse_v2/fuse205/alex-scripts
$S/fuse_setup_runs.sh <Composition> $S --short --algos "nopool tperank" --iterations 300 --max-atoms 60 --gpu l40 --stack 4
$S/fuse_submit_stack.sh 4 --flush     # after your last setup call
```
(edit the conda line in `$S/submit_FUSE` to your own first, see section 2)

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
pip install -e .
cd -
```

Install it **editable** (`-e`): FUSE then runs straight from the repo, so `git pull` updates it, and the run scripts can find `alex-scripts/` through the install.

Check it worked:

```bash
python -c "import fuse205, mace, chgnet, torch; print('ok', torch.__version__, torch.version.cuda)"
```

On a GPU node, `python -c "import torch; print(torch.cuda.is_available())"` should print `True`.

> With the editable install, source edits take effect on the next run. (Jobs already running keep the code they started with.)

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
| `MACE_MODEL` | path to the MACE `.model` file (uncomment the line; see below) |

Then go through the run settings below. The template values were tuned for IGZO, so review them for your system.

### Key settings in `mlgen_mace_input.py`

**System size**
- `composition={'Ca':3,'Ti':2,'O':7}`: one formula unit. `fuse_setup_runs.sh` fills this in for you.
- `max_atoms`: the largest cell FUSE will build during the search, at any point in it.
- `imax_atoms`: the largest cell allowed in the *initial* population. Set it lower than `max_atoms` for big systems, to start with cheaper structures.

**Structure generation (gn-boss), which builds the pool of starting structures**
- `generate_gn_boss_structures=True`: run gn-boss at the start of a fresh run. Restarts skip this step. With `False`, there is no pool and FUSE builds the whole initial population itself.
- `gn_search`: gn-boss's optimiser, `'tpe'` (Bayesian) or `'rand'`. **Don't use `'pso'`:** gn-boss's PSO mode crashes immediately, FUSE carries on with an empty pool, and the run is really a no-pool run. Older runs labelled `pso` are no-pool runs.
- `gn_rand_seed` (not in the template; default `-1`): gn-boss's random seed. With `-1`, FUSE picks a new seed for each run and records it in `output.txt` (`gn-boss random seed: …`), so repeat runs get independent pools. Set an integer to reproduce a pool exactly. (Before this was added, every run used gn-boss's fixed seed of 100, so repeat runs had identical pools.)
- `gn_max_step`: the number of gn-boss generation attempts. More attempts give a bigger, more diverse pool but take longer.
- `gn_zn_range=[1]`: **which numbers of formula units gn-boss builds cells for.** `[1]` means single-formula-unit cells only. For small formula units, try e.g. `[1,2,4]`, keeping the cells under `max_atoms`.
- `ranking='mace'` + `rank_structures='opti'`: relax every generated structure with MACE and write the energies to `reference_structures/ranking.csv`. With MACE, any non-`None` value of `rank_structures` switches ranking on. The `'opti'`/`'sing'` distinction only applies to GULP/SPP ranking. `ranking.csv` also records whether each relaxation converged.
- `rank_energy_floor` (not in the template; default `-15.0` eV/atom): ranking results below this, or non-finite, are treated as exploded relaxations. They are given an energy of `1e20`, logged in `output.txt`, and never pulled into the population.
- `pull_spp_rank`: if `True`, the initial population is drawn **lowest-energy first** from `ranking.csv`. The name is historical, and it works with MACE ranking too. If `False` (and `pull_random=False`), structures are drawn in arbitrary file order, so the ranking above doesn't affect which ones are used. This only matters when the pool is bigger than `initial_gen`, which in practice means long TPE runs (pools of hundreds). In Alex's long TPE runs with `False`, the pool often contained a structure lower in energy than the run's final result.
- `read_exisiting_structures=True` and `path_to_structures='reference_structures'`: tell FUSE to use that pool. Leave these as they are. (The misspelling in `read_exisiting_structures` is FUSE's own.)
- `clear_previous_structures=True`: wipe any old pool before starting a fresh run. `fuse_cont_run.sh` sets this to `False` and `restart=True` for continuations.
- `generate_structures_only=True` would generate and rank the pool, then exit. This is useful for checking the pool before committing GPU time to a search.

**Search and run length**
- `search=2`: basin hopping with reinforcement learning over move types. `1` is plain basin hopping.
- `initial_gen`: how many structures are taken from the pool to form the initial population.
- `iterations`: **the maximum number of structures relaxed in this job.** In the first job, the initial population counts towards it. Each continuation job gets a fresh `iterations` budget.
- `rmax`: **the convergence criterion.** The search counts as converged once this many structures have been tried since the last new global minimum. The counter resets whenever a new minimum is found, and it carries over between continuation jobs. Restarting a converged run exits immediately.
  - So a job ends at whichever comes first, `iterations` or convergence. If `iterations` is small compared with `rmax` (as in the template), expect to continue the run several times with `fuse_cont_run.sh` before it converges.
- `melt_threshold`: after this many steps without an accepted move, FUSE raises the basin-hopping temperature slightly and falls back to plain basin hopping, to escape a local minimum.
- `search_gen_bh=1`: structures per basin-hopping step. Leave this at 1, because FUSE notes known issues with larger generations.
- Not in the template, but available: `T` (basin-hopping acceptance temperature, default 0.02) and `dist_cutoff`/`density_cutoff` (rejection limits for generated structures).

**Calculator**
- `ctype='mace'`: the energy and relaxation calculator for the search.
- The `### chgnet inputs` block (`n_opts`, `relaxer_opts`, `opt_class`, `opt_device`) is **only used by CHGNet and is ignored with MACE.** The MACE relaxation is fixed in `fuse205/run_mace.py`: FIRE to fmax 0.1, rejecting the structure if the max force is still ≥ 0.5, then BFGS to fmax 0.05, both with a variable cell and up to 500 steps each.
- The `params_db`, `reg_params` and `alpha` settings control the reinforcement learning. Leave them as they are.

### MACE model (required)

Set the model in `mlgen_mace_input.py` by uncommenting this line and giving the path to a MACE `.model` file:

```python
os.environ['MACE_MODEL']='/path/to/mace-omat-0-medium.model'
```

- Any MACE model file works: MACE-OMAT, MACE-MP-0, MatPES, or a fine-tuned model. Download the model and point at the file, because shortcut names like `"medium"` don't work here.
- If `MACE_MODEL` isn't set, FUSE falls back to the first `~/mace_models/*omat*.model` file it finds (Alex's original setup). If neither is found, it stops with an error that explains this.
- Energies from different models aren't comparable, so use the same model for every run in one study. Because the path is in each run's input file, you can check later which one a run used.
- The model loads in float64 with cuEquivariance acceleration on GPU (`fuse205/run_mace.py`). If an unusual or fine-tuned model fails to load, try setting `cueq=False` there first.
- MACE runs need a GPU node. `submit_FUSE` already requests one.

### Collapse guard

`run_mace.py` rejects any relaxed structure with two atoms closer than **1.0 Å** (treated as a failed relaxation). That is shorter than any real bond between the elements involved (O–O in O₂ is 1.21 Å), so it only removes model failures and doesn't filter chemistry. Superoxide/peroxide-like O–O pairs (1.0–1.6 Å) are **kept** and reported as `Relax note: O-O pair ...`; count them with `grep -c "Relax note" slurm-*.out`. Change the threshold with `os.environ['FUSE_MIN_DIST']` in `mlgen_mace_input.py` (`'0'` turns it off; systems with hydrogen need it lower or off, O–H is 0.96 Å).

A MACE collapse seen in December 2026 (O–O at 1.01 Å, ~1 eV/atom too low) passes a 1.0 Å guard; such cases are caught afterwards by `fuse_bh_curves.py` (runs far below other runs of the same composition) and the hull's `--pin` warnings.

### How each relaxation ends

`run_mace.py` prints one `Relax outcome:` line per relaxation: `ok`, `fire_unconverged` (FIRE could not get the largest force below 0.5 eV/Å in 500 steps), `bfgs_unconverged` (BFGS used its 500 steps without reaching 0.05 eV/Å), `collapse` (atoms closer than the collapse guard) or `energy_floor` (below `FUSE_MIN_EPA`). Everything except `ok` counts as a failed relaxation (energy 1e20), so it can never become the current or global minimum. Count them with `grep -h "Relax outcome" slurm-*.out | awk '{print $3}' | sort | uniq -c`. Optional backstop: `os.environ['FUSE_MIN_EPA'] = '-8'` (eV/atom; chemistry-dependent, -8 suits In-Ga-Zn-O) or `fuse_setup_runs.sh --min-epa -8`.

### Edit `submit_FUSE`

- Change the `source .../miniconda3/etc/profile.d/conda.sh` line to your own miniconda.
- Check the `conda activate` line matches your env name (`FUSE_205`).
- The account (`su007-bk-gpu`) and partition (`gpu`) are shared group settings, so leave them. Choose the GPU type with the `--gres` lines (A100 by default, L40 commented out); **L40 is recommended** (same speed for FUSE, shorter queues). Keep `--cpus-per-task=8`: the script limits threads to match.

### Automatic continuation and walltime

`submit_FUSE` requests 48 h (the Sulis `gpu` limit; 24 h on the low-priority partition) and the template uses `iterations=300`, which fits in 48 h at the ~4–9 min per relaxation seen so far. A first job does `initial_gen` (100) relaxations plus ~200 basin-hopping steps, and each continuation ~300.

When FUSE finishes its `iterations` without converging (no new global minimum for `rmax`=500 structures), `submit_FUSE` sets `restart=True` and resubmits itself **in the same directory**, up to `MAX_CONT` (4, set at the top of `submit_FUSE`) times. Its state is written to `fuse_state`:

| `fuse_state` | meaning | registry status |
|---|---|---|
| `continuing <jobid>` | next job queued/running | `running` |
| `converged` | reached `rmax` | `converged` |
| `limit` | stopped after `MAX_CONT` continuations, **not converged** | `complete` |
| `failed <code>` | FUSE exited with an error; not resubmitted | `failed` |

**At the end of a finished run** (`converged` or `limit`), `submit_FUSE` runs `alex-scripts/fuse_pickles_to_res.py`: every structure the run relaxed (`structures/*.p`, or inside `structures.zip`) is written as a small `.res` file with its energy to `<run>/fuseall_res/`, and the pickles are **kept** (they're only ~1–25 KB each now, and FUSE needs them to extend a finished run). Set `KEEP_PICKLES=0` at the top of `submit_FUSE` to delete them after conversion. The script is found through the FUSE install, or set `FUSE_SCRIPTS=/path/to/scripts` in your environment. While a run is going it needs its pickles, so don't delete them by hand.

A job killed by the walltime can't resubmit itself; `fuse_update_registry.py` marks it `timeout`. From the second job on, `restart=True` is already set, so you can just `sbatch submit_FUSE` again in that directory. `fuse_update_registry.py` takes the energy from the latest job and sums `time_taken` over all jobs.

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
- `structures/I-*.p`, `S-*.p`: every relaxed structure (initial population, then basin-hopping steps). Converted to `.res` at the end and kept, so the run can be extended (see above)
- `fuseall_res/`: those structures as `.res` files, named `<comp>_<run>_fuseall_<I|S>-<n>.res`. They appear as **FUSE-all** in the hull scripts
- `bondtable.npz`: FUSE generates this itself at the start of the run, so you don't need to supply it

---

## 3. Helper scripts (`alex-scripts/`), optional

These automate the manual steps above when you're running many compositions. Run them with the `FUSE_205` env active, since they need `ase` and `spglib`. Each script has its usage in the header comment.

**Day-to-day:**

| Script | What it does |
|---|---|
| `fuse_setup_runs.sh <composition> [source_dir] [--short] [--registry <csv>] [--algos …] [--iterations N] [--initial-gen N] [--gn-steps N] [--zn-max N] [--time HH:MM:SS]` | Sets up and submits runs for a composition in bulk, with the standard directory layout per search method (`pso`, `rand`, `tpe`, ...) |
| `fuse_cont_run.sh [--dry-run]` | Sets up and submits a continuation of a completed run. Run it from inside the run directory |
| `fuse_RUNX_cont.sh` | Archives the current calculation into the next free `RUN<n>/` and resets the directory |
| `fuse_clean_dir.sh` | Clears out a failed run directory, back to the input files. It asks before deleting |
| `fuse_analysis.sh` | Collects energies and space groups from every `global_minimum.cif` under the current directory |

Notes on `fuse_setup_runs.sh`:
- **It submits 2 jobs per run type straight away,** in `<composition>/<type>[-n]/`. The template `mlgen_mace_input.py` and `submit_FUSE` in `source_dir` are copied in, and the composition and run-type settings are patched. Choose the run types with `--algos "…"` (default `"tpe rand nopool"`):
  - `tpe`, `rand`: gn-boss pool, drawn in file order (`pull_spp_rank=False`)
  - `tperank`, `randrank`: gn-boss pool, drawn lowest MACE energy first (`pull_spp_rank=True`)
  - `nopool`: no gn-boss (`generate_gn_boss_structures=False`)
  - `sample`: wide random sampling rather than a search. No gn-boss, `initial_gen=300` and `iterations=300` (so the job relaxes 300 random structures and does no basin hopping), and `MAX_CONT=0` (one job, ~20 h at typical speeds). All 300 end up in `fuseall_res/`
  - `pso` is rejected, because gn-boss's PSO mode is broken (see above). `nopool` is the equivalent.
- **The composition is given as a formula,** such as `In2Ga2ZnO7` or `Ca3Ti2O7`. It works for any elements, and the template's `composition={...}` line is rewritten to match.
- **`--short`** sets up one exploratory job per run with no convergence target: `iterations=150`, `initial_gen=30`, `MAX_CONT=0`, a 36 h walltime and, for pool runs, `gn_max_step=1000` and `gn_zn_range=[1,4]` (cells of 1–4 formula units). Older short runs (~25–46 structures) were still improving when they stopped, hence ~150. A good pair is `--algos "tperank nopool"`: ranked gn-boss pool against a random start.
- **`--gpu l40|a100`** sets the GPU in each new run's `submit_FUSE` (default: whatever the template has). L40s queue much faster and run FUSE about as fast, even at float64: FUSE's relaxations are limited by CPU-side overhead (~40 ms per optimiser step whatever the cell size), and the GPU is only ~10% busy.
- **`--algos seeded --seed <pile>`** starts runs from your own relaxed structures (e.g. MatterGen) instead of a gn-boss pool. Build the pile once with `fuse_seed_pile.py <folders with relaxed .res> --out <pile>`: it files every structure by its actual composition (from the atoms, not the file name) as CIF, with an `index.csv`. Each seeded run gets its composition's structures that fit `max_atoms` in `reference_structures/`; FUSE ranks them with MACE (quick, they're already relaxed) and starts from the lowest `initial_gen`, keeping the rest for move 14. The run type sets `clear_previous_structures=False` (otherwise FUSE deletes `reference_structures/` at start), `generate_gn_boss_structures=False` and `pull_spp_rank=True`. Note FUSE deletes supplied CIFs it rejects (wrong composition, too many atoms, too-close atoms), which is why the setup copies them from the pile.
- **`--max-atoms N`** sets `max_atoms` and `imax_atoms`. This is FUSE's main cost setting: basin hopping runs in the largest whole number of formula units that fits (In₃GaZn₂O₈ at `max_atoms=100`: 6 × 14 = 84 atoms for the whole search), and relaxation cost rises steeply with cell size. About 60 (3–4 formula units) suits short exploratory runs; keep 100 for long runs aimed at large orderings. With `--short`, gn-boss's cell range is lowered automatically to fit.
- **`--stack N`** runs N runs inside one GPU job instead of one job each (benchmark: ~1.9–2.3× the throughput per GPU hour, because FUSE leaves the GPU mostly idle). Runs are queued in `./.fuse_stack_queue` and each full group of N is submitted as it fills, so groups can mix compositions; after your last setup call, submit any leftovers with `fuse_submit_stack.sh N --flush`. Each run gets 8 CPU threads and writes its output to its own `slurm-<jobid>.out`; everything else (state, conversion, continuation) is as for a normal run. Best with `--short` runs, which need no continuation.
- **Overrides** for any run type: `--iterations N`, `--initial-gen N`, `--gn-steps N`, `--zn-max N`, `--time HH:MM:SS`. `--zn-max` is refused if it would put more atoms in a cell than `max_atoms` (gn-boss would quietly use the wrong composition).
- Run files are copied fresh from `source_dir` for every new run, so template changes reach all new runs, including at compositions you've run before.
- Directories that already exist are skipped and never resubmitted. Without `--registry`, numbering always starts at 1, so a second call for the same composition does nothing. Use a registry to keep adding runs (`-3`, `-4`, ...).

**Registry** (a CSV of every run: composition, method, status, Slurm ID, energy, space group, time). To start a new one, copy the empty template and pass it to `fuse_setup_runs.sh` with `--registry`. It must be an absolute path:

```bash
cp <clone>/fuse_v2/fuse205/alex-scripts/fuse_registry_template.csv ~/fuse-runs/fuse_registry.csv
./fuse_setup_runs.sh In2Ga2ZnO7 ~/fuse-templates --registry ~/fuse-runs/fuse_registry.csv
```

Paths in the registry are relative to the folder the CSV is in, so keep the CSV at the top of your runs folder.

| Script | What it does |
|---|---|
| `fuse_build_registry.py <root_dir> <out.csv>` | Scans the run directories and builds the registry from scratch |
| `fuse_update_registry.py <registry.csv> <root_dir>` | Updates rows marked `running` and fills in results for completed runs |
| `fuse_clean_registry.py <registry.csv> <root_dir> [--apply] [--drop-stale] [--relabel-pso]` | Dry run by default. Marks `running` rows whose job is no longer in `squeue` as `abandoned` (or removes them), removes duplicate rows, flags energies >1 eV/atom from the composition median as `bad_energy`, fills missing times and energies from Slurm output, optionally relabels `pso` as `nopool`, and marks finished runs of compositions that aren't charge-balanced as `off_stoich` (`--keep-off-stoich` only reports them). Makes a backup before writing |
| `fuse_collect_structs.py <registry.csv> [root_dir]` | Gathers all `global_minimum.cif` files and renames them consistently using the registry |
| `fuse_search_value.py <fuseall_summary.csv> [--tol 5] [--per-run <csv>]` | From the converter's summary: per run, whether the best structure came from the initial population or basin hopping, how much basin hopping gained (meV/atom) and how many structures it took to get within `--tol` of the run's best. Grouped into short / long / other runs |
| `fuse_submit_stack.sh N [--flush] [--queue <file>] [--dry-run]` | Submits runs queued by `fuse_setup_runs.sh --stack N`, N per GPU job (via `fuse_stack_runner.sh`), and updates their registry rows to `running` with the shared job ID. `--flush` submits a final smaller group |
| `fuse_seed_pile.py <dirs/globs> --out <pile> [--dry-run] [--pattern '*.res']` | Builds a seed pile for `--algos seeded`: relaxed structures (with energies) filed as CIF by actual composition, plus `index.csv`. Same-name duplicates are filed once (lowest energy kept). Never overwrites; re-running adds new structures only |
| `fuse_pickles_to_res.py <root_dir> <out_dir> [--delete-pickles] [--keep-unconverged] [--dry-run]` | Converts `structures/*.p` (or `structures.zip`) of every finished run under `root_dir` (or a single run) into `.res` files with energies, plus `fuseall_summary.csv`. Skips runs that may still be running (`fuse_state` says `continuing`, a Slurm job of yours in the run folder, or a pickle written in the last `--min-age` hours, default 2), failed relaxations and unconverged structures. Reads old 80 MB pickles without torch/MACE. `--delete-pickles` only removes a run's pickles once all were read. Never overwrites |
| `fuse_harvest_pool.py <root_dir> <out_dir> [--top N] [--window EV] [--registry <csv>]` | Gathers the lowest-energy MACE-relaxed structures from every gn-boss pool (`reference_structures/ranking.csv`) into one folder, with a summary CSV comparing each composition's pool best with its best FUSE result. Exploded or failed relaxations are dropped, identical pools are merged, and existing files are never overwritten |

`fuse_build_registry.py` relies on Alex's directory layout: composition folders must be named as formulas (as `setup_runs` creates them), and runs count as "short" only if their path contains `short-run`. You'll only need it to rebuild a registry from existing runs. If you start from the template, `setup_runs` and `update_registry` keep it up to date.

**One-off migration** (used to convert older, manually organised runs to the structured layout; you can ignore these):
`fuse_rename_dirs.py`, `fuse_run_renumber.sh`, `fuse_assign_unified_labels.py`

---

## 4. Getting updates

```bash
cd ~/APPS/FUSE-stable
git pull
```
That's all with the editable install. (If you installed with plain `pip install .`, switch once: `conda activate FUSE_205 && cd fuse_v2/fuse205 && pip uninstall -y fuse205 && pip install -e . && cd -`.)

Questions → Alex.
