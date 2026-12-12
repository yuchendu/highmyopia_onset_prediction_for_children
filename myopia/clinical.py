"""Frozen-model external evaluation and label-free inference (no training)."""
import json
import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .data import LABELS, MASKS, META, FundusDataset, image_transform, make_loader, file_hash
from .models import RiskModel
from .metrics import metrics, bootstrap


def add_commands(sub):
    for name in ('evaluate', 'predict'):
        p = sub.add_parser(name, help={'evaluate': 'Evaluate a new labeled cohort',
                                      'predict': 'Predict without follow-up labels'}[name])
        p.add_argument('--checkpoint', required=True)
        p.add_argument('--image-root', help='Local directory containing CSV image paths')
        p.add_argument('--extension', choices=['as-is','auto','png','jpg','legacy'], default='as-is')
        p.add_argument('--output-dir', default='results', help='Parent directory for a new result folder')
        p.add_argument('--device', default='auto')
        p.add_argument('--batch-size', type=int, default=8)
        p.add_argument('--workers', type=int, default=0)
        p.add_argument('--threads', type=int, default=0)
        if name == 'evaluate':
            p.add_argument('--csv', required=True)
            p.add_argument('--bootstrap', type=int, default=1000)
        else:
            src = p.add_mutually_exclusive_group(required=True)
            src.add_argument('--csv', help='Unlabeled input manifest')
            src.add_argument('--eye-id', help='Pseudonymous single-eye ID ending in _L or _R')
            p.add_argument('--image', help='Single image file (with --eye-id)')
            for col in META:
                p.add_argument('--'+col.replace('_','-'), type=float, dest=col)


def read_cases(source, config, labeled):
    """External schema: masks optional; no cohort or unused modalities required."""
    d = (source.copy() if isinstance(source, pd.DataFrame) else
         pd.read_csv(source, dtype=str, keep_default_na=False))
    if d.empty:
        raise ValueError('Input must contain at least one eye')
    if 'eye_id' not in d:
        raise ValueError('Missing eye_id')
    d['eye_id'] = d.eye_id.astype(str).str.strip()
    if not d.eye_id.str.fullmatch(r'.+_[LR]').all():
        raise ValueError('eye_id must end in _L or _R')
    if d.eye_id.duplicated().any():
        raise ValueError('Duplicate eye IDs')
    child = d.eye_id.str[:-2]
    if 'child_id' in d:
        if not (d.child_id.astype(str).str.strip() == child).all():
            raise ValueError('child_id must match eye_id without the side suffix')
    d['child_id'] = child
    if config['mode'] != 'metadata':
        if 'img' not in d or d.img.isna().any() or (d.img.astype(str).str.strip()=='').any():
            raise ValueError('Image models require img for every eye')
        d['img'] = d.img.astype(str).str.strip().str.replace('\\','/',regex=False)
        if d.img.duplicated().any():
            raise ValueError('Duplicate image paths')
    if config['mode'] != 'fundus':
        for col in config['columns']:
            if col not in d:
                raise ValueError(f'Missing required baseline feature: {col}')
            d[col] = pd.to_numeric(d[col], errors='raise')
            if not np.isfinite(d[col].to_numpy(float)).all():
                raise ValueError(f'Non-finite baseline feature: {col}')
    if labeled:
        for label, mask in zip(LABELS,MASKS):
            if label not in d:
                d[label] = np.nan
            else:
                d[label] = pd.to_numeric(d[label].replace(r'^\s*$', np.nan, regex=True), errors='raise')
            if not d[label].dropna().isin([0,1]).all():
                raise ValueError(f'{label} must be 0, 1 or blank')
            observed = d[label].notna().astype(int)
            if mask in d:
                supplied = pd.to_numeric(d[mask], errors='raise')
                if not np.array_equal(supplied.to_numpy(), observed.to_numpy()):
                    raise ValueError(f'{mask} disagrees with {label}')
            d[mask] = observed
        if not d[LABELS].notna().any(axis=1).all():
            raise ValueError('Each evaluation eye needs at least one observed label; use predict otherwise')
    else:
        if any(col in d for col in LABELS+MASKS):
            raise ValueError('Predict takes unlabeled inputs; remove label/mask columns or use evaluate')
        for col in LABELS:
            d[col] = np.nan  # Dataset interface only; no loss or metrics in predict.
    return d.reset_index(drop=True)


def restore(a):
    if a.batch_size < 1 or a.workers < 0 or a.threads < 0:
        raise ValueError('Invalid runtime settings')
    if a.threads:
        torch.set_num_threads(a.threads)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else torch.device(a.device)
    if dev.type not in ('cpu','cuda') or (dev.type=='cuda' and not torch.cuda.is_available()):
        raise ValueError('Select an available CPU or CUDA device')
    state = torch.load(a.checkpoint, map_location='cpu', weights_only=True)
    c = state['config']
    if state.get('format_version') != 1 or c.get('head') != 'C2_individual_logit_increment':
        raise ValueError('Expected a C2 v1-format trained checkpoint')
    stats = state['metadata_stats']
    th = np.asarray(state['thresholds'], dtype=float)
    if th.shape != (3,) or not np.isfinite(th).all() or (th<0).any() or (th>1.0000011).any():
        raise ValueError('Invalid saved thresholds')
    if c['mode'] != 'fundus':
        mean, std = np.asarray(stats['mean']), np.asarray(stats['std'])
        if mean.shape != (len(c['columns']),) or std.shape != mean.shape or not np.isfinite(mean).all() or not np.isfinite(std).all() or (std<=0).any():
            raise ValueError('Invalid saved clinical normalization')
    model = RiskModel(c['model'], c['mode'], c['image_size'], len(c['columns']),
                      init='random', weights=None, freeze=c['freeze'])
    model.load_state_dict(state['model_state'], strict=True)
    model.to(dev).eval()
    return state, model, dev


@torch.inference_mode()
def infer(model, d, c, stats, a, dev, image_root, extension):
    tr = image_transform(c['image_size'],c['mean'],c['std'],training=False)
    ds = FundusDataset(d, image_root, tr, c['mode'], c['columns'], stats, extension)
    if ds.paths:
        paths = [p.resolve() for p in ds.paths]
        root = Path(image_root).resolve()
        if any(not p.is_relative_to(root) for p in paths):
            raise ValueError('Image resolves outside image root')
        if len(set(paths)) != len(paths):
            raise ValueError('Multiple eye IDs resolve to the same image')
    ld = make_loader(ds, a.batch_size, a.workers, False, c['seed'], dev.type=='cuda')
    p = np.empty((len(d),3),dtype=np.float32)
    for x,m,_,idx in ld:
        logits = model(x.to(dev),m.to(dev))
        p[idx.numpy()] = logits.float().sigmoid().cpu().numpy()
    if not np.isfinite(p).all() or np.any(np.diff(p,axis=1)<-1e-7):
        raise RuntimeError('Invalid or nonmonotonic C2 predictions')
    return p


def write_json(path, value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8')


def new_output(a):
    out = Path(a.output_dir)/a.command/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True,exist_ok=False)
    return out


def export_predictions(out, d, p, th, labeled):
    cols = ['eye_id','child_id']
    if labeled:
        cols += LABELS+MASKS
    # Export only identifiers and results; no local paths or unnecessary clinical data.
    result = d[cols].copy()
    for t in range(3):
        result[f'prob_y{t+1}'] = p[:,t]
        result[f'pred_y{t+1}'] = (p[:,t]>=th[t]).astype(int)
    result.to_csv(out/'predictions.csv',index=False)
    return result


def provenance(state,a,d):
    c=state['config']
    return {'model':c['model'],'mode':c['mode'],'baseline_features':list(c['columns']) if c['mode']!='fundus' else [],
            'checkpoint_sha256':file_hash(a.checkpoint),'checkpoint_epoch':state['epoch'],
            'input_csv_sha256':file_hash(a.csv) if a.csv else None,
            'n_eyes':len(d),'n_children':int(d.child_id.nunique()),'thresholds':state['thresholds'],
            'threshold_source':'frozen development validation thresholds',
            'loss_used_in_training':c['loss'],'research_use_only':True}


def evaluate(a):
    if a.bootstrap < 0:
        raise ValueError('bootstrap must be nonnegative')
    state,model,dev = restore(a); c=state['config']; th=state['thresholds']
    d=read_cases(a.csv,c,True)
    y=d[LABELS].to_numpy(float)
    reversal=np.zeros(len(d),dtype=bool)
    for i in range(3):
        for j in range(i+1,3):
            reversal |= (y[:,i]==1)&(y[:,j]==0)
    if reversal.any():
        logging.warning('%d eyes have observed positive-to-negative transitions; retained for external validation.',reversal.sum())
    p=infer(model,d,c,state['metadata_stats'],a,dev,a.image_root,a.extension)
    r=metrics(y,p,th)
    r.update(provenance(state,a,d),evaluation_type='external', observed_reversal_eyes=int(reversal.sum()))
    r['matches_development_split_hashes']=[s for s,h in state.get('label_hashes',{}).items() if h==r['input_csv_sha256']]
    if r['matches_development_split_hashes']:
        logging.warning('Input matches a development split; not an independent external cohort.')
    if a.bootstrap:
        r['child_cluster_bootstrap']=bootstrap(y,p,d.child_id.to_numpy(),th,a.bootstrap,c['seed'])
        r['bootstrap_replicates_requested']=a.bootstrap
    out=new_output(a)
    export_predictions(out,d,p,th,True)
    pd.DataFrame(r['years']).T.to_csv(out/'annual_metrics.csv',index_label='year')
    write_json(out/'metrics.json',r)
    print(pd.DataFrame(r['years']).T.to_string()); print(f'EVALUATE_DIR={out}')
    return out


def predict(a):
    state,model,dev=restore(a); c=state['config']; root=a.image_root; ext=a.extension
    clinical={col:getattr(a,col) for col in META if getattr(a,col) is not None}
    if a.csv:
        if a.image or clinical:
            raise ValueError('With --csv, put image and clinical inputs in the CSV')
        d=read_cases(a.csv,c,False)
    else:
        row={'eye_id':a.eye_id,**clinical}
        if c['mode']!='metadata':
            if not a.image: raise ValueError('Single-eye image model requires --image')
            if a.image_root: raise ValueError('Use --image alone for single-eye inference')
            path=Path(a.image).resolve(strict=True)
            row['img']=path.name; root=path.parent; ext='as-is'
        elif a.image:
            raise ValueError('Clinical-only checkpoint does not use images')
        d=read_cases(pd.DataFrame([row]),c,False)
    p=infer(model,d,c,state['metadata_stats'],a,dev,root,ext)
    out=new_output(a)
    result=export_predictions(out,d,p,state['thresholds'],False)
    write_json(out/'prediction_info.json',provenance(state,a,d))
    if len(d)==1:
        print(result.to_string(index=False))
    print(f'PREDICT_DIR={out}')
    return out
