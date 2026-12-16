#!/usr/bin/env python3
# fuse_pickles_to_res.py
# Converts every structure FUSE relaxed (<run>/structures/I-*.p and S-*.p, or the same files inside
# <run>/structures.zip for runs that converged with zip_on_converge) into a small .res
# file with its energy, so all of a run's structures can go through ML_runner / the hull,
# not just global_minimum.cif. Optionally deletes the pickles afterwards.
#
# Usage: python3 fuse_pickles_to_res.py <root_dir> <out_dir> [--delete-pickles] [--keep-unconverged]
#                                       [--dry-run]
#   <root_dir> can be a whole runs tree or a single run directory.
#
#   Output: <out_dir>/<composition>_<run>_fuseall_<I|S>-<n>.res   (e.g. In3Ga7Zn2O17_rand-s8_fuseall_S-24.res)
#           <out_dir>/fuseall_summary.csv
#   Energies are FUSE's per-atom MACE energies, written as total energy in the .res TITL line.
#
# Safety:
#   * Runs that may still be going are skipped entirely (FUSE needs structures/*.p to number new
#     structures, schedule RL updates and restart): fuse_state says 'continuing', a Slurm job of
#     yours (squeue) is running in or below the run directory, or a pickle was written less than
#     --min-age hours ago (default 2). Old runs have no fuse_state, hence the last two checks.
#   * --delete-pickles removes a run's pickles only after every one of them was read, and only
#     for finished runs. Old runs without fuse_state count as finished; don't delete pickles of
#     an old run you still intend to continue.
#   * Existing output files are never overwritten.
#
# Older pickles carry the whole MACE calculator (~80 MB each). They are read WITHOUT torch/MACE:
# calculator/model objects are replaced by empty placeholders, so this runs on a login node.

import argparse, csv, io, math, os, pickle, re, shutil, subprocess, sys, time, zipfile

ELEMENTS = set('''H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se
Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb
Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu'''.split())
TOKEN = re.compile(r'([A-Z][a-z]?)(\d*)')
# modules whose objects are only ever part of an attached calculator / model
STUB_PREFIXES = ('torch', 'mace', 'e3nn', 'cuequivariance', 'opt_einsum', 'torch_geometric',
                 'chgnet', 'orb_models', 'matgl', 'dgl', 'sevenn', 'mattersim')


def is_formula(name):
    if not re.fullmatch(r'([A-Z][a-z]?\d*)+', name):
        return False
    els = [el for el, _ in TOKEN.findall(name)]
    return len(els) >= 2 and all(el in ELEMENTS for el in els) and len(set(els)) == len(els)


def composition_dir(run_dir):
    d = os.path.abspath(run_dir)
    while os.path.dirname(d) != d:
        if is_formula(os.path.basename(d)):
            return d
        d = os.path.dirname(d)
    return None


def job_touches_run(job_dir, run_dir):
    """True if a job working in job_dir may be writing to run_dir: same dir, a dir inside the run
    (e.g. cont1/), or a run dir containing it. A job in a composition folder or above (such as this
    conversion job) does not count."""
    if job_dir == run_dir or job_dir.startswith(run_dir + os.sep):
        return True
    if run_dir.startswith(job_dir + os.sep):
        c = composition_dir(job_dir)
        return c is not None and os.path.realpath(c) != job_dir
    return False


PICK = re.compile(r'(?:^|/)([IS]-\d+)\.p$')


def find_runs(root, out_abs):
    """yield (run_dir, kind) with kind 'dir' (structures/) or 'zip' (structures.zip)"""
    for dirpath, dirnames, filenames in os.walk(root):
        if os.path.abspath(dirpath).startswith(out_abs):
            dirnames[:] = []; continue
        if os.path.basename(dirpath) == 'structures' and any(PICK.search(f) for f in filenames):
            yield os.path.dirname(dirpath), 'dir'
        if 'structures.zip' in filenames and not os.path.isdir(os.path.join(dirpath, 'structures')):
            yield dirpath, 'zip'


def list_pickles(run_dir, kind):
    """[(stem, size, opener)]"""
    if kind == 'dir':
        sd = os.path.join(run_dir, 'structures')
        out = []
        for f in sorted(os.listdir(sd)):
            m = PICK.search(f)
            if m:
                p = os.path.join(sd, f)
                out.append((m.group(1), os.path.getsize(p), (lambda p=p: open(p, 'rb'))))
        return out
    zp = os.path.join(run_dir, 'structures.zip')
    try:
        zf = zipfile.ZipFile(zp)
    except zipfile.BadZipFile:
        return []
    return [(PICK.search(i.filename).group(1), i.file_size, (lambda n=i.filename: zf.open(n)))
            for i in zf.infolist() if PICK.search(i.filename)]


def delete_pickles(run_dir, kind):
    if kind == 'dir':
        sd = os.path.join(run_dir, 'structures')
        for f in os.listdir(sd):
            if PICK.search(f):
                os.remove(os.path.join(sd, f))
        return
    zp = os.path.join(run_dir, 'structures.zip')   # rewrite the archive without the pickles
    tmp = zp + '.tmp'
    with zipfile.ZipFile(zp) as src, zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as dst:
        for i in src.infolist():
            if not PICK.search(i.filename):
                dst.writestr(i, src.read(i.filename))
    os.replace(tmp, zp)


class _Stub:
    """Placeholder for calculator/model objects: accepts any construction or state."""
    def __init__(self, *a, **k): pass
    def __setstate__(self, state): pass
    def __call__(self, *a, **k): return _Stub()
    def __getattr__(self, name):
        if name.startswith('__'):
            raise AttributeError(name)
        return _Stub()


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.split('.')[0] in STUB_PREFIXES:
            return _Stub
        try:
            return super().find_class(module, name)
        except Exception:
            return _Stub
    def persistent_load(self, pid):
        return _Stub()


def load_record(opener):
    with opener() as fh:
        return _Unpickler(fh).load()


def write_res(atoms, energy_per_atom, name, path):
    from ase.io.res import Res
    at = atoms.copy()
    at.info = {'name': name}
    res = Res(at)
    res.energy = energy_per_atom * len(at)
    res.pressure = 0.0
    res.write_file(path, write_info=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('root'); ap.add_argument('out_dir')
    ap.add_argument('--delete-pickles', action='store_true')
    ap.add_argument('--keep-unconverged', action='store_true')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--min-age', type=float, default=2.0,
                    help='skip runs with a pickle newer than this many hours (default 2)')
    a = ap.parse_args()
    try:
        q = subprocess.run(['squeue', '--me', '-h', '-o', '%i %Z'], capture_output=True, text=True, timeout=60)
        if q.returncode != 0:
            raise OSError(q.stderr)
        me = os.environ.get('SLURM_JOB_ID')   # this job itself (e.g. called from submit_FUSE) doesn't count
        job_dirs = [os.path.realpath(l.split(None, 1)[1]) for l in q.stdout.splitlines()
                    if len(l.split(None, 1)) == 2 and l.split()[0] != me]
    except Exception as e:
        job_dirs = []
        print(f"warning: could not query squeue ({str(e).strip()[:80]}); relying on fuse_state and --min-age only")
    now = time.time()
    out_abs = os.path.abspath(a.out_dir)
    if not a.dry_run:
        os.makedirs(a.out_dir, exist_ok=True)

    rows, totals = [], dict(runs=0, skipped_running=0, pickles=0, written=0, exists=0, failed=0,
                            unconverged=0, unreadable=0, no_comp=0, freed=0)
    for run_dir, kind in find_runs(a.root, out_abs):
        pick = list_pickles(run_dir, kind)
        if not pick:
            continue
        try:
            state = open(os.path.join(run_dir, 'fuse_state')).read().split()
        except OSError:
            state = []
        rd = os.path.realpath(run_dir)
        live = [d for d in job_dirs if job_touches_run(d, rd)]
        newest = 0.0
        if kind == 'dir':
            sd = os.path.join(run_dir, 'structures')
            newest = max((os.path.getmtime(os.path.join(sd, f)) for f in os.listdir(sd) if PICK.search(f)), default=0.0)
        why = None
        if state and state[0] == 'continuing':
            why = 'fuse_state says continuing'
        elif live:
            why = 'a Slurm job is running in ' + os.path.relpath(live[0], rd)
        elif now - newest < a.min_age * 3600:
            why = f'pickle written {(now - newest) / 3600:.1f} h ago'
        if why:
            totals['skipped_running'] += 1
            print(f"skip (may still be running: {why}): {run_dir}")
            continue
        cdir = composition_dir(run_dir)
        if cdir is None:
            totals['no_comp'] += 1
            print(f"skip (no composition-named folder above it): {run_dir}")
            continue
        comp = os.path.basename(cdir)
        label = os.path.relpath(run_dir, cdir).replace(os.sep, '-')
        if label == '.':
            label = 'run'
        totals['runs'] += 1
        n = dict(pickles=len(pick), written=0, exists=0, failed=0, unconverged=0, unreadable=0)
        size = 0
        for stem, fsize, opener in pick:
            size += fsize
            try:
                rec = load_record(opener)
                at, e = rec.get('atoms'), rec.get('energy')
                e = float(e)
            except Exception:
                n['unreadable'] += 1; continue
            if at is None or not hasattr(at, 'get_positions') or not math.isfinite(e) or abs(e) >= 1e19:
                n['failed'] += 1; continue
            if rec.get('converged') is False and not a.keep_unconverged:
                n['unconverged'] += 1; continue
            name = f"{comp}_{label}_fuseall_{stem}"
            dest = os.path.join(a.out_dir, name + '.res')
            if os.path.exists(dest):
                n['exists'] += 1
            elif not a.dry_run:
                write_res(at, e, name, dest)
                n['written'] += 1
            else:
                n['written'] += 1
            rows.append({'composition': comp, 'run': label, 'structure': stem, 'energy_ev_per_atom': f"{e:.6f}",
                         'natoms': len(at), 'converged': rec.get('converged'), 'file': name + '.res',
                         'source': os.path.join(run_dir, 'structures.zip:' if kind == 'zip' else 'structures', stem + '.p')})
        for k in n:
            totals[k] += n[k]
        msg = (f"{comp:14s} {label + (' [zip]' if kind == 'zip' else ''):22s} pickles {n['pickles']:4d}  written {n['written']:4d}  already {n['exists']:3d}  "
               f"failed {n['failed']:3d}  unconverged {n['unconverged']:3d}  unreadable {n['unreadable']:3d}  "
               f"({size / 1e6:,.0f} MB)")
        all_read = n['unreadable'] == 0
        if a.delete_pickles and not a.dry_run and all_read:
            delete_pickles(run_dir, kind)
            totals['freed'] += size
            msg += "  -> pickles deleted"
        elif a.delete_pickles and not all_read:
            msg += "  -> pickles KEPT (some unreadable)"
        print(msg)

    if rows and not a.dry_run:
        summ = os.path.join(a.out_dir, 'fuseall_summary.csv')
        new = not os.path.exists(summ)
        # a re-run (e.g. after a run was extended) finds the earlier .res files already present;
        # only add rows for files the summary doesn't list yet, so it never holds duplicates
        listed = set() if new else {r.get('file') for r in csv.DictReader(open(summ))}
        rows = [r for r in rows if r['file'] not in listed]
        with open(summ, 'a', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else ['file'])
            if new:
                w.writeheader()
            w.writerows(rows)
    print(f"\n{totals['runs']} runs, {totals['pickles']} pickles: {totals['written']} written, {totals['exists']} already present, "
          f"{totals['failed']} failed relaxations, {totals['unconverged']} unconverged, {totals['unreadable']} unreadable; "
          f"{totals['skipped_running']} running runs skipped" + (f"; {totals['freed'] / 1e9:,.1f} GB freed" if totals['freed'] else ""))
    if a.dry_run:
        print("dry run: nothing written or deleted")


if __name__ == '__main__':
    main()
