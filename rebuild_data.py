"""Rebuild observed annual eye-level high-myopia status; group split by child."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

SPLITS = ('train', 'valid', 'test')
YEARS = (1, 2, 3)
BASE = ['eye_id', 'img', 'se_0', 'al', 'gender', 'age']
RATIOS = np.array([.70, .15, .15])


def rebuild(source, out, seed=42):
    out.mkdir(parents=True, exist_ok=True)
    d = pd.concat([pd.read_csv(source / f'{s}_2_{y}.csv', dtype={'eye_id': str, 'img': str})
                   .assign(original_split=s, year=y) for s in SPLITS for y in YEARS], ignore_index=True)
    assert d.eye_id.str.endswith(('_L', '_R')).all()
    assert not d.duplicated(['eye_id', 'year']).any()
    assert d.label.isin([0, 1]).all()
    assert not d[BASE].isna().any().any()
    assert d.groupby('eye_id')[BASE[1:]].nunique().max().max() == 1
    d['child_id'] = d.eye_id.str[:-2]
    d['cohort'] = d.img.str.replace('\\', '/', regex=False).str.split('/').str[0]
    assert d.groupby('child_id').cohort.nunique().max() == 1
    w = d.pivot(index='eye_id', columns='year', values='label').reindex(columns=YEARS)
    bad = pd.Series(False, index=w.index)
    for a in YEARS:
        for b in YEARS:
            if a < b:
                bad |= (w[a] == 1) & (w[b] == 0)
    d[d.eye_id.isin(w.index[bad])].to_csv(out / 'excluded_reversal_eyes.csv', index=False)
    d = d[~d.eye_id.isin(w.index[bad])].copy()
    w = w.loc[~bad]
    # Stratify children by cohort and any observed positive eye. Choose a candidate
    # using label-count balance only, never model performance or image features.
    child = d.groupby('child_id').agg(cohort=('cohort', 'first'), any_pos=('label', 'max')).sort_index()
    ids = child.index
    features = [np.ones(len(ids))]
    for y in YEARS:
        for c in sorted(d.cohort.unique()):
            for label in (0, 1):
                features.append(d[(d.year == y) & (d.cohort == c) & (d.label == label)]
                                .groupby('child_id').size().reindex(ids, fill_value=0).to_numpy())
    A = np.stack(features, axis=1)
    target = RATIOS[:, None] * A.sum(axis=0)[None, :]
    rng = np.random.default_rng(seed)
    strata = [ids.get_indexer(g.index) for _, g in child.groupby(['cohort', 'any_pos'])]
    best = None
    for _ in range(500):
        assignment = np.empty(len(ids), dtype=int)
        for group in strata:
            raw = RATIOS * len(group)
            n = np.floor(raw).astype(int)
            order = np.argsort(-(raw - n), kind='stable')
            n[order[:len(group)-n.sum()]] += 1
            shuffled = rng.permutation(group)
            for i, part in enumerate(np.split(shuffled, np.cumsum(n)[:-1])):
                assignment[part] = i
        counts = np.stack([A[assignment == i].sum(axis=0) for i in range(3)])
        score = np.sum((counts-target)**2 / np.maximum(target, 1))
        if best is None or score < best[0]:
            best = (score, assignment.copy())
    child['split'] = np.array(SPLITS)[best[1]]
    d['split'] = d.child_id.map(child.split)
    assert d.groupby('child_id').split.nunique().max() == 1
    assert d.groupby('img').split.nunique().max() == 1
    assert len(d) == int(w.notna().sum().sum())
    wide = d.drop_duplicates('eye_id').set_index('eye_id')[BASE[1:] + ['child_id','cohort','split']].join(w.rename(columns={y:f'label_y{y}' for y in YEARS}))
    for y in YEARS:
        wide[f'mask_y{y}'] = wide[f'label_y{y}'].notna().astype(int)
    wide.reset_index().to_csv(out/'eye_manifest.csv', index=False)
    child.to_csv(out/'child_split.csv')
    (out/'labels_status').mkdir(exist_ok=True)
    (out/'labels_joint').mkdir(exist_ok=True)
    for s in SPLITS:
        wide[wide.split == s].reset_index().to_csv(out/'labels_joint'/f'{s}.csv', index=False)
        for y in YEARS:
            part=d[(d.split == s) & (d.year == y)]
            part[BASE + ['label']].to_csv(out/'labels_status'/f'{s}_2_{y}.csv',index=False)
    summary = d.groupby(['year','split']).label.agg(n='size', positive='sum').reset_index()
    summary['negative'] = summary.n - summary.positive
    summary.to_csv(out/'split_summary.csv',index=False)
    print(summary.to_string(index=False))
    print(f'{len(d)} observed records; {len(wide)} eyes; {len(child)} children; {bad.sum()} excluded eyes')

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--seed',type=int,default=42)
    a=p.parse_args(); rebuild(a.source,a.out,a.seed)
