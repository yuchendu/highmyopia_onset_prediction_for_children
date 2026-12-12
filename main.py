"""Train, test, externally evaluate, or predict with C2 high-myopia models."""
import argparse
import json
import logging
import random
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from myopia.data import (META, LABELS, read_split, assert_disjoint, file_hash, fit_metadata,
                         image_transform, FundusDataset, make_loader)
from myopia.models import RiskModel, REGISTRY, MEAN, STD, LEGACY_MEAN, LEGACY_STD
from myopia.engine import epoch
from myopia import clinical
from myopia.metrics import metrics, select_thresholds, bootstrap

ROOT=Path(__file__).resolve().parent
DEFAULT_DATA=ROOT/'data/prepared/labels_joint'


def save_json(path,obj):
    Path(path).write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True


def device_for(name):
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu') if name=='auto' else torch.device(name)
    if device.type not in ('cpu','cuda'): raise ValueError('Use CPU or CUDA')
    if device.type=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    return device


def frames(label_dir,columns,splits):
    paths={s:Path(label_dir)/f'{s}.csv' for s in splits}
    data={s:read_split(p,columns) for s,p in paths.items()}
    for i,a in enumerate(splits):
        for b in splits[i+1:]: assert_disjoint(data[a],data[b])
    return data,{s:file_hash(p) for s,p in paths.items()}


def build_model(c,restore=False):
    return RiskModel(c['model'],c['mode'],c['image_size'],len(c['columns']),
                     init='random' if restore else c['init'],
                     weights=None if restore else c['weights'],freeze=c['freeze'])


def loader(frame,c,stats,device,training=False):
    tr=image_transform(c['image_size'],c['mean'],c['std'],training,c['augment'])
    ds=FundusDataset(frame,c['image_root'],tr,c['mode'],c['columns'],stats,c['extension'])
    return make_loader(ds,c['batch_size'],c['workers'],training,c['seed'],device.type=='cuda')


def loss_config(c,device):
    return dict(kind=c['loss'],pos_weight=torch.tensor(c['pos_weight'],dtype=torch.float32,device=device),
                gamma=c['gamma'],alpha=c['alpha'])


def predictions(path,frame,p,thresholds):
    d=frame[['eye_id','child_id','cohort','img','se_0','al','gender','age',*LABELS]].copy()
    for t in range(3):
        d[f'prob_y{t+1}']=p[:,t]
        d[f'pred_y{t+1}']=(p[:,t]>=thresholds[t]).astype(int)
    d.to_csv(path,index=False)


def checkpoint(path,model,opt,scheduler,scaler,c,stats,hashes,e,score,thresholds):
    obj={'format_version':1,'config':c,'model_state':model.state_dict(),'optimizer_state':opt.state_dict(),
         'scheduler_state':scheduler.state_dict(),'scaler_state':scaler.state_dict(),'metadata_stats':stats,
         'label_hashes':hashes,'epoch':e,'validation_macro_ap':score,'thresholds':thresholds}
    tmp=path.with_suffix('.tmp'); torch.save(obj,tmp); tmp.replace(path)


def train(a):
    c=vars(a).copy(); c.pop('command'); c['head']='C2_individual_logit_increment'
    c['label_dir']=str(Path(c['label_dir']).resolve()); c['output_dir']=str(Path(c['output_dir']).resolve())
    if c['image_root'] is not None: c['image_root']=str(Path(c['image_root']).resolve())
    if c['weights'] is not None: c['weights']=str(Path(c['weights']).resolve())
    if c['mode']=='metadata':
        c.update(model='metadata_mlp',init='random',freeze=False,weights=None)
    elif c['model']=='metadata_mlp': raise ValueError('metadata_mlp requires --mode metadata')
    if c['init']=='auto':
        c['init']='local' if c['weights'] else ('foundation' if c['model'] in ('dinov2','dinov3') else 'imagenet')
    allowed={'resnet50':('random','imagenet','local'),'densenet121':('random','imagenet','local'),
             'convnext_tiny':('random','imagenet','local'),'retfound_mae':('random','local'),
             'dinov2':('random','foundation','local'),'dinov3':('random','foundation','local'),'metadata_mlp':('random',)}
    if c['init'] not in allowed[c['model']]: raise ValueError(f'Invalid init for {c["model"]}; RETFound needs --weights official CFP file')
    if (c['init']=='local') != bool(c['weights']): raise ValueError('Local initialization requires --weights; other init modes must omit it')
    if c['freeze'] and c['init']=='random': raise ValueError('Do not freeze a random encoder')
    c['image_size']=c['image_size'] or REGISTRY[c['model']][0]
    if c['image_size']<32 or c['image_size']%REGISTRY[c['model']][1]: raise ValueError('Incompatible image size')
    if c['model']=='retfound_mae' and c['image_size']!=224: raise ValueError('RETFound requires 224')
    if c['normalization']=='auto': c['normalization']='imagenet'
    c['mean'],c['std']=(LEGACY_MEAN,LEGACY_STD) if c['normalization']=='legacy' else (MEAN,STD)
    if not c['columns'] or not set(c['columns']).issubset(META) or len(set(c['columns']))!=len(c['columns']): raise ValueError('Use distinct baseline columns')
    if c['epochs']<1 or c['patience']<1 or c['batch_size']<2 or c['workers']<0 or c['lr']<=0: raise ValueError('Invalid training settings')
    if not 0<=c['alpha']<=1 or c['gamma']<0 or not 0<c['specificity']<=1 or c['max_pos_weight']<1: raise ValueError('Invalid loss or threshold settings')
    if c['threads']>0: torch.set_num_threads(c['threads'])
    seed_all(c['seed']); dev=device_for(c['device']); c['training_device']=str(dev)
    # Only train and validation are read for optimization; hash test file for later identity check.
    d,h=frames(c['label_dir'],c['columns'],['train','valid','test'])
    tr_y=d['train'][LABELS].to_numpy(float)
    pos=(tr_y==1).sum(0); neg=(tr_y==0).sum(0)
    if (pos==0).any() or (neg==0).any(): raise ValueError('Training needs both classes for every year')
    if any(d['valid'][col].nunique()!=2 for col in LABELS): raise ValueError('Validation needs both classes for every year')
    c['pos_weight']=np.minimum(neg/pos,c['max_pos_weight']).tolist()
    stats=fit_metadata(d['train'],c['columns']) if c['mode']!='fundus' else None
    c['weights_sha256']=file_hash(c['weights']) if c['weights'] else None
    model=build_model(c).to(dev)
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=c['lr'],weight_decay=c['weight_decay'])
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=c['epochs'])
    amp=bool(c['amp'] and dev.type=='cuda'); scaler=torch.amp.GradScaler('cuda',enabled=amp)
    train_loader=loader(d['train'],c,stats,dev,True); valid_loader=loader(d['valid'],c,stats,dev)
    run=Path(c['output_dir'])/c['mode']/c['model']/(datetime.now().strftime('%Y%m%d_%H%M%S_%f')+f'_seed{c["seed"]}')
    ck=run/'checkpoints'; ck.mkdir(parents=True)
    save_json(run/'config.json',c); save_json(run/'metadata_stats.json',stats); save_json(run/'label_hashes.json',h)
    best=-1.; best_epoch=0; history=[]; lc=loss_config(c,dev)
    for e in range(1,c['epochs']+1):
        lr=opt.param_groups[0]['lr']
        tl,ty,tp=epoch(model,train_loader,dev,lc,opt,scaler,amp)
        vl,vy,vp=epoch(model,valid_loader,dev,lc,amp=amp)
        tm=metrics(ty,tp); th=select_thresholds(vy,vp,c['specificity']); vm=metrics(vy,vp,th)
        score=vm['macro_ap']; scheduler.step()
        row={'epoch':e,'lr':lr,'train_loss':tl,'valid_loss':vl,'train_macro_ap':tm['macro_ap'],'valid_macro_ap':score}
        for t,r in vm['years'].items():
            for k in ('ap','auprc_trapezoid','recall','specificity','precision','auroc','brier'):
                row[f'valid_y{t}_{k}']=r[k]
        history.append(row); pd.DataFrame(history).to_csv(run/'history.csv',index=False)
        checkpoint(ck/'last.pt',model,opt,scheduler,scaler,c,stats,h,e,score,th)
        if score>best:
            best,best_epoch=score,e
            checkpoint(ck/'best.pt',model,opt,scheduler,scaler,c,stats,h,e,score,th)
            save_json(run/'validation_metrics.json',vm); predictions(run/'validation_predictions.csv',d['valid'],vp,th)
        logging.info('Epoch %d | train loss %.4f | valid loss %.4f | valid mAP %.4f | best %.4f (epoch %d)',e,tl,vl,score,best,best_epoch)
        if e-best_epoch>=c['patience']: break
    print(f'RUN_DIR={run}')
    return run


def test(a):
    ck=Path(a.checkpoint).resolve(); state=torch.load(ck,map_location='cpu',weights_only=True)
    c=state['config'].copy(); stats=state['metadata_stats']; dev=device_for(a.device)
    if a.threads>0: torch.set_num_threads(a.threads)
    if a.label_dir: c['label_dir']=str(Path(a.label_dir).resolve())
    if a.image_root: c['image_root']=str(Path(a.image_root).resolve())
    if a.batch_size: c['batch_size']=a.batch_size
    if a.workers is not None: c['workers']=a.workers
    if a.extension: c['extension']=a.extension
    d,h=frames(c['label_dir'],c['columns'],['test'])
    if h['test']!=state['label_hashes']['test']: raise ValueError('Test CSV differs from locked experiment; restore original test split')
    model=build_model(c,True).to(dev); model.load_state_dict(state['model_state'],strict=True)
    ld=loader(d['test'],c,stats,dev); loss,y,p=epoch(model,ld,dev,loss_config(c,dev),amp=bool(c['amp'] and dev.type=='cuda'))
    th=state['thresholds']; result=metrics(y,p,th); result['loss']=loss
    result['checkpoint_epoch']=state['epoch']; result['threshold_source']='validation, target specificity '+str(c['specificity'])
    result['test_sha256']=h['test']
    if a.bootstrap>0: result['child_cluster_bootstrap']=bootstrap(y,p,d['test'].child_id.to_numpy(),th,a.bootstrap,c['seed'])
    out=ck.parent.parent/('test_'+ck.stem); out.mkdir(exist_ok=True)
    save_json(out/'metrics.json',result); predictions(out/'predictions.csv',d['test'],p,th)
    pd.DataFrame(result['years']).T.to_csv(out/'annual_metrics.csv',index_label='year')
    print(json.dumps({k:v for k,v in result.items() if k!='child_cluster_bootstrap'},indent=2)); print(f'TEST_DIR={out}')
    return result


def parser():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='command',required=True)
    t=sub.add_parser('train'); t.add_argument('--label-dir',default=str(DEFAULT_DATA)); t.add_argument('--output-dir',default=str(ROOT/'runs'))
    t.add_argument('--mode',choices=['fundus','metadata','combine'],default='fundus')
    t.add_argument('--model',choices=REGISTRY,default='resnet50'); t.add_argument('--init',choices=['auto','random','imagenet','foundation','local'],default='auto'); t.add_argument('--weights'); t.add_argument('--freeze',action='store_true')
    t.add_argument('--image-root'); t.add_argument('--image-size',type=int); t.add_argument('--extension',choices=['auto','as-is','png','jpg','legacy'],default='legacy'); t.add_argument('--normalization',choices=['auto','imagenet','legacy'],default='auto'); t.add_argument('--augment',choices=['mild','none'],default='mild')
    t.add_argument('--columns',nargs='+',default=list(META)); t.add_argument('--loss',choices=['bce','weighted_bce','focal'],default='bce'); t.add_argument('--max-pos-weight',type=float,default=50); t.add_argument('--gamma',type=float,default=2); t.add_argument('--alpha',type=float,default=.75)
    t.add_argument('--lr',type=float,default=1e-4); t.add_argument('--weight-decay',type=float,default=1e-4); t.add_argument('--epochs',type=int,default=50); t.add_argument('--patience',type=int,default=12); t.add_argument('--batch-size',type=int,default=16); t.add_argument('--workers',type=int,default=0); t.add_argument('--seed',type=int,default=42); t.add_argument('--device',default='auto'); t.add_argument('--amp',action='store_true'); t.add_argument('--threads',type=int,default=0); t.add_argument('--specificity',type=float,default=.9)
    s=sub.add_parser('test'); s.add_argument('--checkpoint',required=True); s.add_argument('--label-dir'); s.add_argument('--image-root'); s.add_argument('--extension',choices=['auto','as-is','png','jpg','legacy']); s.add_argument('--batch-size',type=int); s.add_argument('--workers',type=int); s.add_argument('--device',default='auto'); s.add_argument('--threads',type=int,default=0); s.add_argument('--bootstrap',type=int,default=1000)
    clinical.add_commands(sub)
    return p

if __name__=='__main__':
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')
    args=parser().parse_args()
    commands={'train':train,'test':test,'evaluate':clinical.evaluate,'predict':clinical.predict}
    commands[args.command](args)
