#!/usr/bin/env python3
"""
Everything the paper's data section needs, read from the split file.

Standalone: it imports nothing from the project, so it can be dropped into any
directory and run. Prints, and optionally writes as CSVs:

  what the split file contains and how many spectra are in each split;
  the number of spectra in each of the five charge states, per split and in
  total, taken from the four charge bits at the end of the input vector;
  the number of bins in each frequency half and a check that every target
  spectrum sums to one over each half;
  the fraction of spectra with no detectable peak in each UIB band, which is
  the "empty fraction" column of the paper's Table 2;
  a check that no molecule has its charge states split across train, validation
  and test, when the file carries uid arrays.

Given --structures-csv (a table with a uid column and a smiles column) it adds
the carbon-count range, the number of nitrogen-substituted (PANH) species and
their share, the elements present, and charge state against PAH or PANH. That
part needs rdkit; everything else does not.

Usage
-----
python inspect_split.py --split-npz data/split.npz
python inspect_split.py --split-npz data/split.npz --structures-csv data/structures.csv --output-dir reports
"""
import argparse
import os
import re
from collections import Counter

import numpy as np
from scipy.signal import find_peaks

BIN_WIDTH = 11.81
LOW_SPLIT = 1966.37
CHARGE_MAP = {0: 'anion', 1: 'cation', 2: 'neutral', 3: 'dication'}
ALL_CHARGES = ['anion', 'neutral', 'cation', 'dication', 'trication']
UIB_WINDOWS = {
    '3.3': (3030.0, 60.0), '6.2': (1614.0, 70.0), '7.7': (1299.0, 85.0),
    '8.6': (1163.0, 40.0), '11.2': (893.0, 35.0), '12.7': (787.0, 70.0),
}
HIGH_BANDS = {'3.3'}
PROMINENCE_RATIO = 0.1


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--split-npz', required=True)
    p.add_argument('--structures-csv', default=None)
    p.add_argument('--output-dir', default=None)
    return p.parse_args()


def get(data, *names):
    for n in names:
        if n in data:
            return data[n]
    return None


def charges_of(X):
    out = []
    for bits in X[:, -4:]:
        out.append('trication' if bits.sum() == 0 else CHARGE_MAP[int(np.argmax(bits))])
    return np.array(out)


def rule(title):
    print('\n' + title)
    print('-' * len(title))


def main():
    args = parse_args()
    data = np.load(args.split_npz, allow_pickle=True)
    if args.output_dir:
        os.makedirs(args.output_dir, exist_ok=True)

    rule('Arrays in the split file')
    for k in sorted(data.files):
        print(f'  {k:16s} {np.shape(data[k])}')

    splits = {}
    for name in ('train', 'val', 'test'):
        X = get(data, f'X_{name}')
        if X is None:
            continue
        lo = get(data, f'y_{name}_low', f'Y_{name}_low')
        hi = get(data, f'y_{name}_high', f'Y_{name}_high')
        uids = get(data, f'uids_{name}', f'uid_{name}')
        splits[name] = {'X': X, 'low': lo, 'high': hi,
                        'uids': None if uids is None else np.array([str(u) for u in uids]),
                        'charge': charges_of(X)}
    if not splits:
        raise SystemExit('No X_train / X_val / X_test arrays found.')

    total = sum(v['X'].shape[0] for v in splits.values())
    rule('Spectra per split')
    for name, v in splits.items():
        print(f'  {name:6s} {v["X"].shape[0]:6d}   input dimension {v["X"].shape[1]}')
    print(f'  {"total":6s} {total:6d}')

    rule('Charge states (number of spectra)')
    header = '  ' + 'charge'.ljust(12) + ''.join(n.rjust(9) for n in splits) + 'total'.rjust(9) + 'share'.rjust(9)
    print(header)
    counts = {n: Counter(v['charge']) for n, v in splits.items()}
    present = [c for c in ALL_CHARGES if any(counts[n][c] for n in splits)]
    lines = []
    for c in present:
        row = [counts[n][c] for n in splits]
        t = sum(row)
        print('  ' + c.ljust(12) + ''.join(str(x).rjust(9) for x in row) + str(t).rjust(9) + f'{100*t/total:8.1f}%')
        lines.append([c] + row + [t])
    print('  ' + 'all'.ljust(12) + ''.join(str(sum(counts[n].values())).rjust(9) for n in splits) + str(total).rjust(9))

    first = next(iter(splits.values()))
    if first['low'] is not None and first['high'] is not None:
        n_low, n_high = first['low'].shape[1], first['high'].shape[1]
        rule('Spectral grid')
        print(f'  low half  {n_low} bins, {0.0:.2f} to {(n_low-1)*BIN_WIDTH:.2f} cm^-1')
        print(f'  high half {n_high} bins, {LOW_SPLIT:.2f} to {LOW_SPLIT+(n_high-1)*BIN_WIDTH:.2f} cm^-1')
        print(f'  assumed bin width {BIN_WIDTH} cm^-1, split at {LOW_SPLIT} cm^-1')
        for name, v in splits.items():
            for half in ('low', 'high'):
                sums = v[half].sum(axis=1)
                print(f'  {name:6s} {half:5s} target sums: min {sums.min():.6f}, max {sums.max():.6f}')

    te = splits.get('test')
    if te is not None and te['low'] is not None:
        y = np.concatenate([te['low'], te['high']], axis=1)
        n_low = te['low'].shape[1]
        axis = np.concatenate([np.arange(n_low) * BIN_WIDTH,
                               LOW_SPLIT + np.arange(te['high'].shape[1]) * BIN_WIDTH])
        rule('Test spectra with no detectable peak in each UIB band')
        for band, (centre, half_width) in UIB_WINDOWS.items():
            mask = (axis >= centre - half_width) & (axis <= centre + half_width)
            empty = 0
            for row in y:
                region_max = row[n_low:].max() if band in HIGH_BANDS else row[:n_low].max()
                seg = row[mask] / (row.sum() + 1e-12)
                prom = max(PROMINENCE_RATIO * region_max, 1e-6)
                peaks, _ = find_peaks(seg, prominence=prom)
                empty += len(peaks) == 0
            print(f'  {band:>5s} um   {empty:5d} of {len(y)}   empty fraction {empty/len(y):.2f}')

    if all(v['uids'] is not None for v in splits.values()):
        rule('Leakage check')
        base = {}
        for name, v in splits.items():
            for u in v['uids']:
                base.setdefault(re.sub(r'[^A-Za-z0-9]+', '', u.lower()), set()).add(name)
        shared = {k: s for k, s in base.items() if len(s) > 1}
        print(f'  {len(base)} distinct uids; {len(shared)} appear in more than one split')
        if shared:
            print('  examples:', list(shared)[:5])
            print('  note: uids are compared verbatim, so this only catches exact repeats,')
            print('  not two charge states written with different uid suffixes.')
    else:
        rule('Leakage check')
        print('  skipped: the split file does not carry uid arrays for every split.')

    if args.structures_csv:
        import pandas as pd
        from rdkit import Chem
        rule('Structures')
        table = pd.read_csv(args.structures_csv).astype({'uid': str})
        facts = {}
        for uid, smi in zip(table['uid'], table['smiles']):
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue
            el = Counter(a.GetSymbol() for a in mol.GetAtoms())
            facts[uid] = (el.get('C', 0), el.get('N', 0) > 0, set(el))
        rows = []
        for name, v in splits.items():
            if v['uids'] is None:
                continue
            for u, c in zip(v['uids'], v['charge']):
                if u in facts:
                    nc, panh, el = facts[u]
                    rows.append((name, c, nc, panh, el))
        if not rows:
            print('  no uid in the split file matched the structure table.')
        else:
            nc = np.array([r[2] for r in rows])
            panh = np.array([r[3] for r in rows])
            print(f'  matched {len(rows)} of {total} spectra')
            print(f'  carbon count: min {nc.min()}, median {int(np.median(nc))}, max {nc.max()}')
            print(f'  PANH (nitrogen-substituted): {panh.sum()} spectra, {100*panh.mean():.1f} per cent')
            print('  elements present:', ', '.join(sorted({e for r in rows for e in r[4]})))
            print('\n  charge state against PAH / PANH')
            for c in present:
                sel = [r for r in rows if r[1] == c]
                if sel:
                    npanh = sum(r[3] for r in sel)
                    print(f'    {c:11s} PAH {len(sel)-npanh:6d}   PANH {npanh:6d}')
            if args.output_dir:
                pd.DataFrame(rows, columns=['split', 'charge', 'n_carbon', 'is_panh', 'elements']).to_csv(
                    os.path.join(args.output_dir, 'split_structures.csv'), index=False)

    if args.output_dir:
        import pandas as pd
        pd.DataFrame(lines, columns=['charge'] + list(splits) + ['total']).to_csv(
            os.path.join(args.output_dir, 'split_charge_composition.csv'), index=False)
        print(f'\nCSVs written to {args.output_dir}')


if __name__ == '__main__':
    main()
