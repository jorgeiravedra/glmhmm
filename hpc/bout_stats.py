#!/usr/bin/env python3
"""Measure behaviour bout statistics and pick DesignConfig.behavior_n_basis.

Run this BEFORE adding a behavior_basis variant to config.json. Expanding a
sustained state onto the temporal basis is degenerate in a way that expanding
a continuous signal is not: the convolved columns differ only near
transitions, so once bouts exceed the lag window the block collapses toward
one dimension and the extra columns cost n_eff for nothing.

`eff_rank_of_basis` is the dimensions actually bought by n_basis columns,
measured on the real labels through the real edge mask. Set
behavior_n_basis at or just above the worst value across groups.

    python hpc/bout_stats.py --config hpc/config.json
    python hpc/bout_stats.py --config hpc/config.json --variant ar0
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from glmhmm.config import DesignConfig
from glmhmm.data import behavior_bout_stats, parse_session


def load_keys(cfg: dict, full_data, features, labels) -> list:
    goa = {a: g for g, lst in cfg['animals'].items() for a in lst}
    sf = cfg['session_filter']
    excl = set(sf.get('exclude_days', []))
    toks = set(sf.get('cond_tokens', []))
    out = []
    for k in sorted(set(full_data) & set(features) & set(labels)):
        m = parse_session(k, goa)
        if not m:
            continue
        if m['group'] != sf['group'] or m['day'] in excl:
            continue
        if toks and m['cond_norm'] not in toks:
            continue
        out.append(k)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True, type=Path)
    ap.add_argument('--variant', default='ar0',
                    help='which variant\'s DesignConfig to measure under; '
                         'the basis geometry is what matters')
    ap.add_argument('--short-s', type=float, default=0.2,
                    help='threshold for the short-bout columns (s)')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()

    cfg = json.loads(a.config.read_text())
    root = Path(cfg['project_root'])
    full_data = pd.read_pickle(root / cfg['data']['full_data'])
    features = pd.read_pickle(root / cfg['data']['features'])
    labels = pd.read_pickle(root / cfg['data']['labels'])

    spec = {k: v for k, v in cfg['variants'][a.variant].items()
            if not k.startswith('_')}
    dcfg = DesignConfig(**spec)
    keys = load_keys(cfg, full_data, features, labels)
    print(f'{len(keys)} sessions, '
          f'{len({parse_session(k)["animal"] for k in keys})} animals, '
          f'variant {a.variant!r}, lag window '
          f'{dcfg.lag_max_s - dcfg.lag_min_s:.1f} s, n_basis {dcfg.n_basis}')

    bs = behavior_bout_stats(keys, full_data, features, labels, dcfg,
                             short_s=a.short_s)
    print()
    print(bs.round(3).to_string(index=False))

    live = bs.dropna(subset=['eff_rank_of_basis'])
    if len(live):
        worst = float(live.eff_rank_of_basis.max())
        rec = max(1, min(int(round(worst + 0.5)), int(dcfg.n_basis)))
        print(f'\nworst eff_rank across groups: {worst:.2f} of '
              f'{dcfg.n_basis} -> behavior_n_basis = {rec}')
        print('  columns beyond that add design width and buy no dimensions.')
    dead = bs[bs.n_bouts == 0]['group'].tolist()
    if dead:
        print(f'  never-occupied groups (pruned from the pooled design): '
              f'{dead}')

    out = Path(a.out) if a.out else root / 'results' / 'behavior_bout_stats.csv'
    out.parent.mkdir(parents=True, exist_ok=True)
    bs.to_csv(out, index=False)
    print(f'\nwrote {out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
