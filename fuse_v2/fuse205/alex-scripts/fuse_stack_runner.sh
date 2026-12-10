#!/bin/bash
# fuse_stack_runner.sh - runs several FUSE run folders at once inside ONE GPU job.
# Submitted by fuse_submit_stack.sh (which sets the Slurm options); not meant to be sbatch'ed by hand.
#
# Each folder runs its own submit_FUSE as a plain script (its #SBATCH lines are just comments here),
# so FUSE, fuse_state, the end-of-run pickle conversion and any continuation behave exactly as in a
# normal job. Each run gets SLURM_CPUS_PER_TASK / (number of runs) CPU threads, and its output goes to
# <run>/slurm-<jobid>.out, where the registry tools look for it.
# A run with MAX_CONT > 0 that needs a continuation resubmits itself as a normal single job.
#
# Usage (from fuse_submit_stack.sh): sbatch [options] fuse_stack_runner.sh <run dir> [<run dir> ...]

runs=()
for d in "$@"; do
    if [[ -f "$d/submit_FUSE" && -f "$d/mlgen_mace_input.py" ]]; then runs+=("$d")
    else echo "  skipped (no submit_FUSE / mlgen_mace_input.py): $d"; fi
done
n=${#runs[@]}
(( n >= 1 )) || { echo "no usable run folders given"; exit 1; }
threads=$(( ${SLURM_CPUS_PER_TASK:-$((8 * n))} / n )); (( threads >= 1 )) || threads=1
echo "Stacked FUSE job ${SLURM_JOB_ID:-?}: $n runs, $threads CPU threads each, started $(date)"

pids=()
for d in "${runs[@]}"; do
    ( cd "$d" && FUSE_THREADS=$threads bash submit_FUSE > "slurm-${SLURM_JOB_ID:-stack}.out" 2>&1 ) &
    pids+=($!); echo "  started: $d (pid $!)"
done

status=0
for p in "${pids[@]}"; do wait "$p" || status=1; done
echo; echo "All runs finished $(date). Final states:"
for d in "${runs[@]}"; do echo "  $(cat "$d/fuse_state" 2>/dev/null || echo 'no fuse_state'): $d"; done
exit $status
