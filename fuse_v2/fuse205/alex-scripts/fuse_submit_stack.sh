#!/bin/bash
# fuse_submit_stack.sh - submits prepared FUSE run folders N at a time, each group as ONE GPU job.
#
# Usage: ./fuse_submit_stack.sh <N> [--flush] [--queue <file>] [--dry-run]
#   Reads the queue file written by `fuse_setup_runs.sh ... --stack N` (default ./.fuse_stack_queue,
#   in the folder you ran the setup from). Each full group of N runs is submitted as one job running
#   fuse_stack_runner.sh. Leftover runs (fewer than N) stay queued until more are added, or until
#   you run with --flush, which submits them as a smaller final group.
#   Registry rows written as 'queued_stack' are switched to 'running' with the shared job ID.
#
# Slurm options come from the first run's submit_FUSE (#SBATCH lines: partition, account, GPU,
# memory per CPU), with --cpus-per-task = 8 x runs in the group and the longest --time of the group.
# Benchmark (Dec 2026): 4 runs per GPU gave ~1.9-2.3x the throughput of 4 separate jobs.

N="${1:?Usage: $0 <N> [--flush] [--queue <file>] [--dry-run]}"; shift
[[ "$N" =~ ^[0-9]+$ && "$N" -ge 1 ]] || { echo "Error: N must be a positive whole number"; exit 1; }
QUEUE="$PWD/.fuse_stack_queue"; FLUSH=""; DRY=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --flush) FLUSH=1; shift ;;
        --queue) QUEUE="$2"; shift 2 ;;
        --dry-run) DRY=1; shift ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNNER="$HERE/fuse_stack_runner.sh"
[[ -f "$RUNNER" ]] || { echo "Error: fuse_stack_runner.sh not found next to this script"; exit 1; }
[[ -s "$QUEUE" ]] || { echo "Nothing queued ($QUEUE is empty or missing)"; exit 0; }

mapfile -t LINES < "$QUEUE"     # each line: <absolute run dir>|<registry or empty>|<path in registry>
total=${#LINES[@]}
echo "$total run(s) queued in $QUEUE"

to_secs() { local IFS=:; read -r h m s <<< "$1"; echo $(( 10#$h * 3600 + 10#$m * 60 + 10#$s )); }

i=0; submitted=0
while (( i < total )); do
    k=$(( total - i < N ? total - i : N ))
    (( k < N )) && [[ -z "$FLUSH" ]] && break
    group=("${LINES[@]:i:k}")
    dirs=(); maxt=0; maxtime=""
    for l in "${group[@]}"; do
        d="${l%%|*}"; dirs+=("$d")
        t=$(sed -n 's/^#SBATCH --time=//p' "$d/submit_FUSE" | head -1)
        [[ -n "$t" ]] && (( $(to_secs "$t") > maxt )) && { maxt=$(to_secs "$t"); maxtime=$t; }
    done
    opts=()
    while read -r o; do
        case "$o" in --cpus-per-task=*|--job-name=*|--time=*) ;; *) opts+=("$o") ;; esac
    done < <(sed -n 's/^#SBATCH //p' "${dirs[0]}/submit_FUSE")
    opts+=("--cpus-per-task=$((8 * k))" "--job-name=FUSEx$k")
    [[ -n "$maxtime" ]] && opts+=("--time=$maxtime")

    if [[ -n "$DRY" ]]; then
        echo "would submit: sbatch ${opts[*]} fuse_stack_runner.sh"; printf '    %s\n' "${dirs[@]}"
        job_id="DRYRUN"
    else
        job_id=$(sbatch --parsable --chdir="${dirs[0]}/.." "${opts[@]}" "$RUNNER" "${dirs[@]}") \
            || { echo "Error: sbatch failed; this group and the rest stay queued"; break; }
        echo "job $job_id: $k runs"; printf '    %s\n' "${dirs[@]}"
        # registry: queued_stack -> running, with the shared job ID
        for l in "${group[@]}"; do
            IFS='|' read -r d reg rel <<< "$l"
            [[ -n "$reg" && -f "$reg" ]] || continue
            python3 - "$reg" "$rel" "$job_id" <<'EOF'
import csv, sys
reg, rel, job = sys.argv[1:4]
rows = list(csv.DictReader(open(reg)))
if not rows:
    sys.exit()
fields = list(rows[0].keys()); hit = 0
for r in rows:
    if r['path'] == rel and r['status'] == 'queued_stack':
        r['status'] = 'running'; r['slurm_job_id'] = job; hit += 1
if hit:
    with open(reg, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=fields); w.writeheader(); w.writerows(rows)
EOF
        done
    fi
    i=$(( i + k )); submitted=$(( submitted + k ))
done

if [[ -z "$DRY" ]]; then
    printf '%s\n' "${LINES[@]:submitted}" | sed '/^$/d' > "$QUEUE.tmp" && mv "$QUEUE.tmp" "$QUEUE"
fi
left=$(( total - submitted ))
echo "$submitted submitted, $left still queued" \
    "$( (( left > 0 )) && echo "(run '$0 $N --flush' to submit them as a smaller group)")"
