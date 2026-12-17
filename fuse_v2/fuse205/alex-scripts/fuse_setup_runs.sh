#!/bin/bash
# fuse_setup_runs.sh - Set up and submit FUSE runs for a given composition
# Usage: ./fuse_setup_runs.sh <composition> [source_dir] [--short] [--registry <path>] [--algos "<list>"]
#                             [--iterations N] [--initial-gen N] [--gn-steps N] [--zn-max N] [--time HH:MM:SS]
#                             [--gpu l40|a100] [--max-atoms N] [--stack N] [--min-epa E] [--seed <pile>]
# Example: ./fuse_setup_runs.sh In6Ga2ZnO13
#          ./fuse_setup_runs.sh In6Ga2ZnO13 /path/to/source --short --registry /abs/path/to/fuse_registry.csv
#          ./fuse_setup_runs.sh In6Ga2ZnO13 /path/to/source --algos "tperank nopool"
#
# Run types ("algos"), 2 runs of each are submitted:
#   tpe       gn-boss pool from Bayesian optimisation, pool drawn in file order
#   rand      gn-boss pool from random search, pool drawn in file order
#   tperank   as tpe, but the initial population is drawn lowest-MACE-energy first (pull_spp_rank=True)
#   randrank  as rand, ranked draw
#   nopool    no gn-boss; FUSE builds the whole initial population itself
#             (this is what the old 'pso' runs actually did: gn-boss's PSO mode crashes)
#   seeded    starts from YOUR structures instead of a gn-boss pool: needs --seed <pile> (a folder made by
#             fuse_seed_pile.py, one sub-folder per composition). The composition's structures that fit
#             max_atoms are copied as CIFs into the run's reference_structures/, ranked by MACE (cheap:
#             they are already relaxed), and the lowest initial_gen start the run; the rest stay available
#             to move 14. Sets generate_gn_boss_structures=False, clear_previous_structures=False
#             (otherwise FUSE would wipe reference_structures/ at start) and pull_spp_rank=True.
#   sample    wide random sampling, not a search: no gn-boss, initial_gen=300 random structures,
#             all relaxed and kept (iterations=300, so no basin hopping), one job (MAX_CONT=0).
#             Every relaxed structure ends up in <run>/fuseall_res/*.res for the hull.
# Default: "tpe rand nopool"
#
# --short: one exploratory job per run, no convergence target. Defaults (each can be overridden):
#   iterations=150, initial_gen=30, MAX_CONT=0, --time 36:00:00, and for pool runs
#   gn_max_step=1000 per formula-unit count, gn_zn_range=[1,4] (cells of 1-4 formula units).
#   Basin hopping was still improving at 46 structures in the old short runs (median gain over the
#   initial population 28-93 meV/atom, rising with run length), so short runs are ~150 structures.
#   Good pairs: --algos "tperank nopool" (ranked gn-boss pool vs random start).
# --iterations / --initial-gen / --gn-steps / --zn-max / --time also work for long runs.
# --max-atoms N sets max_atoms and imax_atoms (largest cell, overall and in the initial population).
#   This is FUSE's main cost setting: it caps the cell at the largest whole number of formula units that
#   fits (e.g. 6 x 14 = 84 atoms at max_atoms=100). Runs move between 1 formula unit and the cap (random
#   starts pick 1..cap, moves 11/12 double/triple, nothing shrinks a cell), and relaxation cost grows with
#   cell size. Dec 2026 (fuse_cell_size_check.py, 76 runs at 60): every composition's best Z=1 structure
#   was within 3 meV/atom of its overall best. ~60 (3-4 formula units) suits short runs.
# --stack N: don't submit each run as its own job; queue it in ./.fuse_stack_queue, and submit every
#   full group of N queued runs as ONE GPU job (fuse_submit_stack.sh + fuse_stack_runner.sh), each run
#   with 8 CPU threads. Groups can mix compositions. After the last setup call, submit the leftovers
#   with: fuse_submit_stack.sh N --flush. Best with single-job runs (--short). Registry rows are
#   'queued_stack' until their group is submitted, then 'running' with the shared job ID.
# --min-epa E: relaxed energies below E eV/atom count as failed (FUSE_MIN_EPA in run_mace.py), a
#   backstop against MACE runaways. -8 suits In-Ga-Zn-O (real structures ~ -4 to -6 eV/atom).
# --gpu l40|a100 sets the GPU type in each new run's submit_FUSE (default: whatever the template has).
#   L40s queue much faster and run FUSE about as fast: its relaxations are CPU-bound (GPU ~10% busy).
#
# Run files are always copied from source_dir, so changes to the template reach every new run.set -e

# --- Args ---
COMP="${1:?Usage: $0 <composition> [source_dir] [--short] [--registry <path>]}"
SOURCE_DIR="${2:-$PWD}"
RUN_TYPE="long"
REGISTRY=""
ALGOS="tpe rand nopool"
ITERATIONS=""; INITIAL_GEN=""; GN_STEPS=""; ZN_MAX=""; WALLTIME=""; GPU=""; MAX_ATOMS=""; STACK=""; MIN_EPA=""; SEED=""

shift 2 2>/dev/null || shift $# 2>/dev/null
while [[ $# -gt 0 ]]; do
    case "$1" in
        --short)    RUN_TYPE="short"; shift ;;
        --registry) REGISTRY="$2";   shift 2 ;;
        --algos)    ALGOS="$2";      shift 2 ;;
        --iterations)  ITERATIONS="$2";  shift 2 ;;
        --initial-gen) INITIAL_GEN="$2"; shift 2 ;;
        --gn-steps)    GN_STEPS="$2";    shift 2 ;;
        --zn-max)      ZN_MAX="$2";      shift 2 ;;
        --time)        WALLTIME="$2";    shift 2 ;;
        --gpu)         GPU="$2";         shift 2 ;;
        --max-atoms)   MAX_ATOMS="$2";   shift 2 ;;
        --stack)       STACK="$2";       shift 2 ;;
        --min-epa)     MIN_EPA="$2";     shift 2 ;;
        --seed)        SEED="$2";        shift 2 ;;
        *)          echo "Unknown argument: $1"; exit 1 ;;
    esac
done

if [[ "$RUN_TYPE" == "short" ]]; then
    : "${ITERATIONS:=150}" "${INITIAL_GEN:=30}" "${GN_STEPS:=1000}" "${WALLTIME:=36:00:00}"
    [[ -z "$ZN_MAX" ]] && { ZN_MAX=4; ZN_AUTO=1; }   # default; lowered below if cells would exceed max_atoms
fi
for v in ITERATIONS INITIAL_GEN GN_STEPS ZN_MAX MAX_ATOMS STACK; do
    [[ -z "${!v}" || "${!v}" =~ ^[0-9]+$ ]] || { echo "Error: ${v} must be a whole number, got '${!v}'"; exit 1; }
done
[[ -z "$MIN_EPA" || "$MIN_EPA" =~ ^-?[0-9]+(\.[0-9]+)?$ ]] || { echo "Error: --min-epa must be a number (eV/atom), got '$MIN_EPA'"; exit 1; }
case "$GPU" in
    "") GRES="" ;;
    l40|L40)   GRES="lovelace_l40" ;;
    a100|A100) GRES="ampere_a100" ;;
    *) echo "Error: --gpu must be l40 or a100, got '$GPU'"; exit 1 ;;
esac
[[ -z "$WALLTIME" || "$WALLTIME" =~ ^[0-9]+:[0-9]{2}:[0-9]{2}$ ]] || { echo "Error: --time must be HH:MM:SS"; exit 1; }
if [[ -n "$ITERATIONS" && -n "$INITIAL_GEN" && "$ITERATIONS" -lt "$INITIAL_GEN" ]]; then
    echo "Error: iterations ($ITERATIONS) must be at least initial_gen ($INITIAL_GEN)"; exit 1
fi

for a in $ALGOS; do
    case "$a" in
        tpe|rand|tperank|randrank|nopool|sample) ;;
        seeded) [[ -n "$SEED" ]] || { echo "Error: --algos seeded needs --seed <pile folder> (see fuse_seed_pile.py)"; exit 1; } ;;
        pso) echo "Error: 'pso' is not supported (gn-boss's PSO mode crashes, giving an empty pool). Use 'nopool' for the equivalent run."; exit 1 ;;
        *)   echo "Error: unknown algo '$a' (choose from: tpe rand tperank randrank nopool sample seeded)"; exit 1 ;;
    esac
done

# --- Parse composition from formula string ---
parse_comp() {
    echo "$1" | python3 -c "
import re, sys
f = sys.stdin.read().strip()
if not re.fullmatch(r'([A-Z][a-z]?\d*)+', f):
    sys.exit('Error: composition must be a formula like In2Ga2ZnO7 or Ca3Ti2O7, got: ' + f)
d = {}
for el, n in re.findall(r'([A-Z][a-z]?)(\d*)', f):
    d[el] = d.get(el, 0) + (int(n) if n else 1)
print('{' + ','.join(\"'%s':%d\" % (el, n) for el, n in d.items()) + '}')
"
}

# --- Find next run number from registry ---
get_next_run() {
    local algo="$1"
    local run_type="$2"
    if [[ -z "$REGISTRY" || ! -f "$REGISTRY" ]]; then
        echo 1
        return
    fi
    python3 -c "
import csv, re, sys

registry = '$REGISTRY'
comp     = '$COMP'
algo     = '$algo'
run_type = '$run_type'

max_n = 0
with open(registry) as f:
    for row in csv.DictReader(f):
        if row['stoich'] != comp or row['algo'] != algo or row['type'] != run_type:
            continue
        label = row.get('run_label_unified') or row['run_label']
        n = int(re.sub(r's', '', label))
        if n > max_n:
            max_n = n

print(max_n + 1)
"
}

# --- Compute path relative to registry root ---
get_rel_path() {
    local dir="$1"
    if [[ -n "$REGISTRY" ]]; then
        local registry_root
        # resolve the directory the registry is *listed* in, not the target of a symlinked
        # registry file, so paths stay relative to the runs folder
        registry_root=$(realpath "$(dirname "$REGISTRY")")
        realpath --relative-to="$registry_root" "$dir"
    else
        echo "$dir"
    fi
}

# --- Validate source files exist ---
for f in mlgen_mace_input.py submit_FUSE; do
    if [[ ! -f "$SOURCE_DIR/$f" ]]; then
        echo "Error: '$f' not found in $SOURCE_DIR"
        exit 1
    fi
done

COMP_DICT=$(parse_comp "$COMP") || exit 1
if ! grep -q "^composition={[^}]*}" "$SOURCE_DIR/mlgen_mace_input.py"; then
    echo "Error: no 'composition={...}' line found in $SOURCE_DIR/mlgen_mace_input.py"; exit 1
fi

if [[ -n "$MAX_ATOMS" ]]; then
    fu=$(python3 -c "import re;print(sum(int(n or 1) for _,n in re.findall(r'([A-Z][a-z]?)(\d*)','$COMP')))")
    (( MAX_ATOMS >= fu )) || { echo "Error: --max-atoms $MAX_ATOMS is smaller than one formula unit of $COMP ($fu atoms)"; exit 1; }
    echo "max_atoms=$MAX_ATOMS: basin hopping in cells of up to $((MAX_ATOMS / fu)) formula units ($(( (MAX_ATOMS / fu) * fu )) atoms) for $COMP"
fi

# gn-boss silently keeps the template's compound for any formula-unit count over max_atoms,
# so refuse a --zn-max that would go past it
if [[ -n "$ZN_MAX" ]]; then
    fu_atoms=$(python3 -c "import re;print(sum(int(n or 1) for _,n in re.findall(r'([A-Z][a-z]?)(\d*)','$COMP')))")
    max_atoms=${MAX_ATOMS:-$(sed -n 's/^max_atoms=\([0-9]*\).*/\1/p' "$SOURCE_DIR/mlgen_mace_input.py")}
    if [[ -n "$max_atoms" && -n "$ZN_AUTO" ]] && (( ZN_MAX * fu_atoms > max_atoms )); then
        ZN_MAX=$(( max_atoms / fu_atoms ))
        echo "gn-boss cells limited to $ZN_MAX formula units ($((ZN_MAX * fu_atoms)) atoms) to stay within max_atoms=$max_atoms"
    fi
    if [[ -n "$max_atoms" ]] && (( ZN_MAX * fu_atoms > max_atoms )); then
        echo "Error: --zn-max $ZN_MAX gives $((ZN_MAX * fu_atoms)) atoms for $COMP, over max_atoms=$max_atoms. Use --zn-max $((max_atoms / fu_atoms)) or less."; exit 1
    fi
fi

# seeded runs: check the pile has this composition before any folder is created
if [[ " $ALGOS " == *" seeded "* ]]; then
    canon=$(python3 -c "
import re; from collections import Counter; from math import gcd; from functools import reduce
c=Counter()
for el,n in re.findall(r'([A-Z][a-z]?)(\\d*)','$COMP'): c[el]+=int(n or 1)
g=reduce(gcd,c.values()); o=['In','Ga','Zn','O']; els=[e for e in o if e in c]+sorted(e for e in c if e not in o)
print(''.join(f'{e}{c[e]//g if c[e]//g>1 else \"\"}' for e in els))")
    ls "$SEED/$canon"/*.cif >/dev/null 2>&1 || { echo "Error: the seed pile has no structures for $COMP (looked in $SEED/$canon)"; exit 1; }
fi

# --- Create parent composition directory if needed ---
if [[ ! -d "$COMP" ]]; then
    mkdir -p "$COMP"
    echo "Created directory: $COMP"

    # Copy and patch mlgen_mace_input.py with composition
    cp "$SOURCE_DIR/mlgen_mace_input.py" "$COMP/"
    cp "$SOURCE_DIR/submit_FUSE" "$COMP/"
    sed -i "s/^composition={[^}]*}/composition=${COMP_DICT}/" "$COMP/mlgen_mace_input.py"
    echo "Patched composition: ${COMP_DICT}"
else
    echo "Directory $COMP already exists — skipping composition setup"
fi

# --- Build algo dir names from registry ---
declare -A PRIMARY_DIR
declare -A SECONDARY_DIR
declare -A PRIMARY_LABEL
declare -A SECONDARY_LABEL

for algo in $ALGOS; do
    next=$(get_next_run "$algo" "$RUN_TYPE")
    second=$(( next + 1 ))

    if [[ "$RUN_TYPE" == "short" ]]; then
        PRIMARY_DIR[$algo]="${algo}-s${next}"
        SECONDARY_DIR[$algo]="${algo}-s${second}"
        PRIMARY_LABEL[$algo]="s${next}"
        SECONDARY_LABEL[$algo]="s${second}"
    else
        if [[ $next -eq 1 ]]; then
            PRIMARY_DIR[$algo]="$algo"
        else
            PRIMARY_DIR[$algo]="${algo}-${next}"
        fi
        SECONDARY_DIR[$algo]="${algo}-${second}"
        PRIMARY_LABEL[$algo]="${next}"
        SECONDARY_LABEL[$algo]="${second}"
    fi
done

# --- Create algorithm subdirectories and copy files ---
# Only directories created in this invocation are patched and submitted;
# existing ones are left untouched (never re-submitted).
declare -A NEW_DIR
for algo in $ALGOS; do
    for dir in "${PRIMARY_DIR[$algo]}" "${SECONDARY_DIR[$algo]}"; do
        if [[ -d "$COMP/$dir" ]]; then
            echo "  WARNING: $COMP/$dir already exists — skipping (will not be submitted)"
            continue
        fi
        mkdir -p "$COMP/$dir"
        NEW_DIR[$dir]=1
        cp "$SOURCE_DIR/mlgen_mace_input.py" "$SOURCE_DIR/submit_FUSE" "$COMP/$dir/"
        sed -i "s/^composition={[^}]*}/composition=${COMP_DICT}/" "$COMP/$dir/mlgen_mace_input.py"
        if [[ -n "$GRES" ]]; then   # comment out every --gres line, then use (or add) the chosen one
            s_="$COMP/$dir/submit_FUSE"
            sed -i 's/^#SBATCH --gres=/##SBATCH --gres=/' "$s_"
            if grep -q "^##SBATCH --gres=gpu:$GRES:1" "$s_"; then
                sed -i "0,/^##SBATCH --gres=gpu:$GRES:1/s//#SBATCH --gres=gpu:$GRES:1/" "$s_"
            else
                sed -i "0,/^#SBATCH --partition=/s//#SBATCH --gres=gpu:$GRES:1\n&/" "$s_"
            fi
            [[ $(grep -c "^#SBATCH --gres=gpu:$GRES:1" "$s_") == 1 && $(grep -c "^#SBATCH --gres=" "$s_") == 1 ]] \
                || { echo "Error: could not set the GPU to $GRES in $s_"; exit 1; }
        fi
    done
done
echo "Created subdirectories: $(for a in $ALGOS; do echo -n "${PRIMARY_DIR[$a]} ${SECONDARY_DIR[$a]} "; done)"

# --- Patch gn_search and submit ---
for algo in $ALGOS; do
    primary="${PRIMARY_DIR[$algo]}"
    secondary="${SECONDARY_DIR[$algo]}"

    for dir in "$primary" "$secondary"; do
        [[ -z "${NEW_DIR[$dir]}" ]] && continue
        f="$COMP/$dir/mlgen_mace_input.py"
        case "$algo" in
            nopool)
                sed -i "s/^generate_gn_boss_structures=[A-Za-z]*/generate_gn_boss_structures=False/" "$f"
                grep -q "^generate_gn_boss_structures=False" "$f" || { echo "Error: could not set generate_gn_boss_structures=False in $f"; exit 1; }
                echo "  $dir: patched generate_gn_boss_structures=False (no pool)" ;;
            seeded)
                tmpl_max=$(sed -n 's/^max_atoms=\([0-9]*\).*/\1/p' "$f")
                n_seed=$(python3 - "$SEED" "$COMP" "${MAX_ATOMS:-$tmpl_max}" "$COMP/$dir/reference_structures" <<'PYEOF'
import csv, os, re, shutil, sys
from collections import Counter
from math import gcd
from functools import reduce
pile, comp, maxat, dest = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
c = Counter()
for el, n in re.findall(r'([A-Z][a-z]?)(\d*)', comp): c[el] += int(n or 1)
g = reduce(gcd, c.values()); order = ['In', 'Ga', 'Zn', 'O']
els = [e for e in order if e in c] + sorted(e for e in c if e not in order)
canon = ''.join(f"{e}{c[e] // g if c[e] // g > 1 else ''}" for e in els)
src = os.path.join(pile, canon)
if not os.path.isdir(src):
    print(f"ERROR no folder {src}"); sys.exit()
nat = {}
idx = os.path.join(pile, 'index.csv')
if os.path.exists(idx):
    for r in csv.DictReader(open(idx)):
        nat[os.path.basename(r['file'])] = int(r['natoms'])
os.makedirs(dest, exist_ok=True); n = 0
for f in sorted(os.listdir(src)):
    if not f.endswith('.cif'): continue
    if f not in nat:
        from ase.io import read
        nat[f] = len(read(os.path.join(src, f)))
    if nat[f] <= maxat:
        shutil.copy2(os.path.join(src, f), os.path.join(dest, f)); n += 1
print(n)
PYEOF
)
                [[ "$n_seed" =~ ^[0-9]+$ && "$n_seed" -gt 0 ]] || { echo "Error: no seed structures copied for $COMP/$dir (${n_seed:-none}; pile $SEED)"; exit 1; }
                sed -i "s/^generate_gn_boss_structures=[A-Za-z]*/generate_gn_boss_structures=False/; s/^clear_previous_structures=[A-Za-z]*/clear_previous_structures=False/; s/^pull_spp_rank=[A-Za-z]*/pull_spp_rank=True/" "$f"
                grep -q "^generate_gn_boss_structures=False" "$f" && grep -q "^clear_previous_structures=False" "$f" && grep -q "^pull_spp_rank=True" "$f" \
                    && grep -q "^read_exisiting_structures *= *True" "$f" && grep -q "^path_to_structures *= *'reference_structures'" "$f" \
                    || { echo "Error: could not apply seeded settings in $f"; exit 1; }
                echo "  $dir: seeded with $n_seed structures from $SEED (gn-boss off, keep reference_structures, ranked draw)" ;;
            sample)
                sed -i "s/^generate_gn_boss_structures=[A-Za-z]*/generate_gn_boss_structures=False/" "$f"
                sed -i "s/^initial_gen=[0-9]*/initial_gen=300/; s/^iterations=[0-9]*/iterations=300/" "$f"
                sed -i "s/^MAX_CONT=[0-9]*/MAX_CONT=0/" "$COMP/$dir/submit_FUSE"
                grep -q "^initial_gen=300" "$f" && grep -q "^iterations=300" "$f" && grep -q "^generate_gn_boss_structures=False" "$f" \
                    && grep -q "^MAX_CONT=0" "$COMP/$dir/submit_FUSE" \
                    || { echo "Error: could not apply sample settings in $COMP/$dir"; exit 1; }
                echo "  $dir: patched sample run (no pool, initial_gen=300, iterations=300, MAX_CONT=0)" ;;
            *)
                search="${algo%rank}"
                ranked=False; [[ "$algo" == *rank ]] && ranked=True
                sed -i "s/gn_search='[^']*'/gn_search='${search}'/" "$f"
                sed -i "s/^generate_gn_boss_structures=[A-Za-z]*/generate_gn_boss_structures=True/" "$f"
                sed -i "s/^pull_spp_rank=[A-Za-z]*/pull_spp_rank=${ranked}/" "$f"
                grep -q "^pull_spp_rank=${ranked}" "$f" || { echo "Error: could not set pull_spp_rank in $f"; exit 1; }
                echo "  $dir: patched gn_search='${search}', pull_spp_rank=${ranked}" ;;
        esac
        [[ "$algo" == sample ]] && continue   # sample runs keep their own settings
        s="$COMP/$dir/submit_FUSE"; done_=""
        set_num() {  # set_num <file> <name> <value>: replace a "name=<integer>" line
            sed -i "s/^$2=[0-9]*/$2=$3/" "$1"
            grep -q "^$2=$3\b" "$1" || { echo "Error: could not set $2=$3 in $1"; exit 1; }
            done_+=" $2=$3"
        }
        if [[ -n "$MIN_EPA" ]]; then
            sed -i "/^#*os.environ\['FUSE_MIN_EPA'\]/d" "$f"
            sed -i "0,/^import os/s//import os\nos.environ['FUSE_MIN_EPA']='$MIN_EPA'   # set by fuse_setup_runs.sh --min-epa/" "$f"
            grep -q "^os.environ\['FUSE_MIN_EPA'\]='$MIN_EPA'" "$f" || { echo "Error: could not set FUSE_MIN_EPA in $f"; exit 1; }
            done_+=" FUSE_MIN_EPA=$MIN_EPA"
        fi
        [[ -n "$MAX_ATOMS" ]]   && set_num "$f" max_atoms "$MAX_ATOMS" && set_num "$f" imax_atoms "$MAX_ATOMS"
        [[ -n "$ITERATIONS" ]]  && set_num "$f" iterations "$ITERATIONS"
        [[ -n "$INITIAL_GEN" ]] && set_num "$f" initial_gen "$INITIAL_GEN"
        if [[ "$algo" != nopool && "$algo" != seeded ]]; then
            [[ -n "$GN_STEPS" ]] && set_num "$f" gn_max_step "$GN_STEPS"
            if [[ -n "$ZN_MAX" ]]; then
                sed -i "s/^gn_zn_range=\[[0-9, ]*\]/gn_zn_range=[1,$ZN_MAX]/" "$f"
                grep -qF "gn_zn_range=[1,$ZN_MAX]" "$f" || { echo "Error: could not set gn_zn_range in $f"; exit 1; }
                done_+=" gn_zn_range=[1,$ZN_MAX]"
            fi
        fi
        [[ "$RUN_TYPE" == short ]] && set_num "$s" MAX_CONT 0
        if [[ -n "$WALLTIME" ]]; then
            sed -i "s/^#SBATCH --time=.*/#SBATCH --time=$WALLTIME/" "$s"
            grep -q "^#SBATCH --time=$WALLTIME" "$s" || { echo "Error: could not set --time in $s"; exit 1; }
            done_+=" time=$WALLTIME"
        fi
        [[ -n "$done_" ]] && echo "  $dir: set$done_"
    done

    for dir in "$primary" "$secondary"; do
        [[ -z "${NEW_DIR[$dir]}" ]] && continue
        rel_path=""
        [[ -n "$REGISTRY" && -f "$REGISTRY" ]] && rel_path=$(get_rel_path "$PWD/$COMP/$dir")
        if [[ -n "$STACK" ]]; then
            echo "$PWD/$COMP/$dir|${REGISTRY:+$(realpath "$REGISTRY")}|$rel_path" >> "$PWD/.fuse_stack_queue"
            job_id="pending"; status="queued_stack"
            echo "  $dir: queued for a stacked job"
        else
            job_id=$(cd "$COMP/$dir" && sbatch submit_FUSE | awk '{print $NF}')
            status="running"
            echo "  $dir: submitted job $job_id"
        fi

        # Append to registry if provided
        if [[ -n "$REGISTRY" && -f "$REGISTRY" ]]; then
            label="${PRIMARY_LABEL[$algo]}"
            [[ "$dir" == "$secondary" ]] && label="${SECONDARY_LABEL[$algo]}"
            raw_n="${label//s/}"
            echo "${COMP},${algo},${raw_n},${label},${RUN_TYPE},${rel_path},${status},${job_id},N/A,N/A,N/A,N/A" >> "$REGISTRY"
            echo "  $dir: appended to registry"
        fi
    done
done

echo ""
if [[ -n "$STACK" ]]; then
    echo "Runs for $COMP queued (type: $RUN_TYPE); submitting any full groups of $STACK:"
    bash "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/fuse_submit_stack.sh" "$STACK" --queue "$PWD/.fuse_stack_queue"
else
    echo "All runs submitted for $COMP (type: $RUN_TYPE)"
fi
[[ -n "$REGISTRY" ]] && echo "Registry updated: $REGISTRY"
