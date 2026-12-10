#!/usr/bin/env python3
# fuse_clean_registry.py
# Cleans a FUSE registry CSV. Dry run by default: prints what it would change.
#
# Usage: python3 fuse_clean_registry.py <registry.csv> <root_dir> [--apply] [--drop-stale]
#                                       [--relabel-pso] [--energy-window EV]
#
# Run fuse_update_registry.py first, so finished runs already have their results.
#
#   stale 'running' rows   status 'running' but the slurm job (and any auto-continuation
#                          job in fuse_state) is not in squeue -> 'abandoned'
#                          (or removed with --drop-stale)
#   duplicate rows         same path more than once -> keep one (the most complete)
#   implausible energies   > EV eV/atom (default 1.0) from that composition's median of
#                          complete runs -> status 'bad_energy' (energy kept for reference)
#   missing time/energy    complete rows with N/A time_taken or energy: filled from the
#                          run's slurm-*.out files where possible (time summed over jobs)
#   --relabel-pso          algo 'pso' -> 'nopool' (gn-boss's PSO mode crashes, so these runs
#                          never had a pool). Paths/directories are not touched.
#   charge balance         finished runs (complete/converged) of compositions that are not charge
#                          balanced (In3+ Ga3+ Zn2+ O2- and common oxidation states) -> status
#                          'off_stoich': kept on record but out of every 'complete' count.
#                          --keep-off-stoich only reports them instead.
#
# With --apply, the original is backed up before writing, unless git already holds it: if the registry
# (or the file its symlink points to) is tracked in a git repo with no uncommitted changes, the last
# commit is the backup. Otherwise it is copied to registry_backups/<name>.<timestamp> next to the real file.

import argparse, csv, glob, os, re, shutil, statistics, subprocess, sys, time

OX = {'In': 3, 'Ga': 3, 'Zn': 2, 'O': -2, 'Al': 3, 'Sn': 4, 'Hf': 4, 'Zr': 4, 'Ti': 4,
      'Mg': 2, 'Ca': 2, 'Sr': 2, 'Ba': 2, 'Li': 1, 'Na': 1, 'K': 1, 'Si': 4, 'Ge': 4,
      'S': -2, 'Se': -2, 'F': -1, 'Cl': -1, 'Br': -1, 'I': -1, 'N': -3}


def num(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def live_jobs():
    try:
        out = subprocess.run(['squeue', '-h', '-u', os.environ.get('USER', ''), '-o', '%i'],
                             capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError) as e:
        sys.exit(f"Could not run squeue ({e}). Run this on the cluster login node.")
    return {l.strip().split('_')[0] for l in out.splitlines() if l.strip()}


def slurm_results(run_dir):
    energy, total, n = None, 0, 0
    for sf in sorted(glob.glob(os.path.join(run_dir, 'slurm-*.out')), key=os.path.getmtime):
        with open(sf, errors='replace') as fh:
            for line in fh:
                m = re.search(r'Lowest energy structure is: \d+ with energy: ([-\d.]+) eV/atom', line)
                if m:
                    energy = m.group(1)
                m = re.search(r'total time: (\d+):(\d+):(\d+)', line)
                if m:
                    h, mi, se = map(int, m.groups()); total += h * 3600 + mi * 60 + se; n += 1
    t = f"{total // 3600}:{total % 3600 // 60:02d}:{total % 60:02d}" if n else None
    return energy, t


def charge(stoich):
    q = 0
    for el, n in re.findall(r'([A-Z][a-z]?)(\d*)', stoich):
        if el not in OX:
            return None
        q += OX[el] * (int(n) if n else 1)
    return q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('registry'); ap.add_argument('root')
    ap.add_argument('--apply', action='store_true')
    ap.add_argument('--drop-stale', action='store_true')
    ap.add_argument('--relabel-pso', action='store_true')
    ap.add_argument('--energy-window', type=float, default=1.0)
    ap.add_argument('--keep-off-stoich', action='store_true',
                    help='only report non-charge-balanced compositions, do not change their status')
    a = ap.parse_args()

    with open(a.registry) as fh:
        rows = list(csv.DictReader(fh))
    fields = list(rows[0].keys())
    log = []
    live = live_jobs()
    print(f"{len(rows)} rows; {len(live)} of your jobs currently in squeue")

    # 1. duplicates: keep the most complete row per path
    rank = {'converged': 0, 'complete': 1, 'running': 2}
    best = {}
    for i, r in enumerate(rows):
        key = r['path']
        score = (rank.get(r['status'], 3), sum(v in ('', 'N/A') for v in r.values()))
        if key not in best or score < best[key][0]:
            best[key] = (score, i)
    keep = {i for _, i in best.values()}
    for i, r in enumerate(rows):
        if i not in keep:
            log.append(f"duplicate removed: {r['path']} ({r['status']})")
    rows = [r for i, r in enumerate(rows) if i in keep]

    # 2. stale running rows
    out = []
    for r in rows:
        if r['status'] == 'running':
            job = r['slurm_job_id']
            run_dir = os.path.join(a.root, r['path'])
            try:
                st = open(os.path.join(run_dir, 'fuse_state')).read().split()
                if st and st[0] == 'continuing' and len(st) > 1:
                    job = st[1]
            except OSError:
                pass
            if job not in live and r['slurm_job_id'] not in live:
                if a.drop_stale:
                    log.append(f"stale running row removed: {r['path']} (job {job} not in squeue)")
                    continue
                r['status'] = 'abandoned'
                log.append(f"stale running -> abandoned: {r['path']} (job {job} not in squeue)")
        out.append(r)
    rows = out

    # 3. fill missing time/energy for finished rows from slurm output
    for r in rows:
        if r['status'] in ('complete', 'converged') and (r['time_taken'] in ('', 'N/A') or num(r['energy_ev_per_atom']) is None):
            e, t = slurm_results(os.path.join(a.root, r['path']))
            changed = []
            if r['time_taken'] in ('', 'N/A') and t:
                r['time_taken'] = t; changed.append(f"time {t}")
            if num(r['energy_ev_per_atom']) is None and e:
                r['energy_ev_per_atom'] = e; changed.append(f"energy {e}")
            if changed:
                log.append(f"filled {', '.join(changed)}: {r['path']}")

    # 4. implausible energies
    by_comp = {}
    for r in rows:
        e = num(r['energy_ev_per_atom'])
        if r['status'] in ('complete', 'converged') and e is not None:
            by_comp.setdefault(r['stoich'], []).append(e)
    for r in rows:
        e = num(r['energy_ev_per_atom'])
        vals = by_comp.get(r['stoich'], [])
        if r['status'] in ('complete', 'converged') and e is not None and len(vals) >= 3:
            med = statistics.median(vals)
            if abs(e - med) > a.energy_window:
                r['status'] = 'bad_energy'
                log.append(f"bad_energy: {r['path']} ({e} eV/atom vs median {med:.3f})")

    # 5. relabel pso
    if a.relabel_pso:
        n = 0
        for r in rows:
            if r['algo'] == 'pso':
                r['algo'] = 'nopool'; n += 1
        if n:
            log.append(f"relabelled {n} 'pso' rows as 'nopool' (paths unchanged)")

    # 6. charge balance
    for s in sorted({r['stoich'] for r in rows}):
        q = charge(s)
        if q in (0, None):
            continue
        these = [r for r in rows if r['stoich'] == s]
        if a.keep_off_stoich:
            log.append(f"REPORT (not changed): {s} is not charge balanced (net {q:+d}); {len(these)} rows")
            continue
        n = 0
        for r in these:
            if r['status'] in ('complete', 'converged'):
                r['status'] = 'off_stoich'; n += 1
        already = sum(r['status'] == 'off_stoich' for r in these) - n
        other = len(these) - n - already
        if n or other:
            log.append(f"off_stoich: {s} is not charge balanced (net {q:+d}); {n} finished rows marked"
                       + (f", {already} already marked" if already else "")
                       + (f", {other} unfinished left as they are" if other else ""))

    print("\n".join(log) if log else "nothing to change")
    statuses = {}
    for r in rows:
        statuses[r['status']] = statuses.get(r['status'], 0) + 1
    print(f"\nresult: {len(rows)} rows; " + ", ".join(f"{k} {v}" for k, v in sorted(statuses.items())))

    if a.apply:
        real = os.path.realpath(a.registry)
        try:
            import subprocess
            clean = subprocess.run(['git', '-C', os.path.dirname(real), 'status', '--porcelain', '--', real],
                                   capture_output=True, text=True, timeout=30)
            tracked = subprocess.run(['git', '-C', os.path.dirname(real), 'ls-files', '--error-unmatch', real],
                                     capture_output=True, text=True, timeout=30)
            in_git = clean.returncode == 0 and tracked.returncode == 0 and clean.stdout.strip() == ''
        except Exception:
            in_git = False
        if in_git:
            bak = 'none needed: the current version is committed in git (git log / git checkout to restore)'
        else:
            bdir = os.path.join(os.path.dirname(real), 'registry_backups')
            os.makedirs(bdir, exist_ok=True)
            bak = os.path.join(bdir, f"{os.path.basename(real)}.{time.strftime('%Y%m%d-%H%M%S')}")
            shutil.copy2(real, bak)
        with open(a.registry, 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=fields); w.writeheader(); w.writerows(rows)
        print(f"written {a.registry} (backup: {bak})")
    else:
        print("\ndry run: nothing written. Re-run with --apply to write (a backup is made first).")


if __name__ == '__main__':
    main()
