import numpy as np
from sklearn.metrics import (average_precision_score,roc_auc_score,precision_recall_curve,auc,
                             brier_score_loss,roc_curve,confusion_matrix)


def score_year(y,p,threshold=None):
    m=np.isfinite(y); y=np.asarray(y)[m].astype(int); p=np.asarray(p)[m]
    n=len(y); pos=int(y.sum()); neg=n-pos
    out={'n':n,'positive':pos,'negative':neg,'prevalence':pos/n if n else None}
    both=pos>0 and neg>0
    out.update(ap=float(average_precision_score(y,p)) if both else None,
               auroc=float(roc_auc_score(y,p)) if both else None,
               brier=float(brier_score_loss(y,p)) if n else None)
    if both:
        pr,re,_=precision_recall_curve(y,p)
        out['auprc_trapezoid']=float(auc(re,pr))
    else: out['auprc_trapezoid']=None
    if threshold is not None and n:
        tn,fp,fn,tp=map(int,confusion_matrix(y,p>=threshold,labels=[0,1]).ravel())
        out.update(threshold=float(threshold),tp=tp,fp=fp,fn=fn,tn=tn,
            recall=tp/pos if pos else None,specificity=tn/neg if neg else None,
            precision=tp/(tp+fp) if tp+fp else 0.,f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.)
    return out


def select_thresholds(y,p,specificity=.9):
    thresholds=[]
    for t in range(3):
        m=np.isfinite(y[:,t]); yy=y[m,t]; pp=p[m,t]
        if len(np.unique(yy))!=2: raise ValueError('Validation needs both classes each year')
        fpr,tpr,thr=roc_curve(yy,pp,drop_intermediate=False)
        eligible=np.flatnonzero(fpr<=1-specificity+1e-12)
        # Maximize validation recall subject to specificity; ties favor greater specificity.
        best=max(eligible,key=lambda k:(tpr[k],-fpr[k],thr[k]))
        thresholds.append(float(thr[best]) if np.isfinite(thr[best]) else 1.000001)
    return thresholds


def metrics(y,p,thresholds=None):
    years=[score_year(y[:,t],p[:,t],None if thresholds is None else thresholds[t]) for t in range(3)]
    aps=[r['ap'] for r in years]
    return {'years':{str(t+1):r for t,r in enumerate(years)},
            'macro_ap':float(np.mean(aps)) if all(v is not None for v in aps) else None,
            'temporal_violation_rate':float(np.any(np.diff(p,axis=1)<-1e-7,axis=1).mean())}


def bootstrap(y,p,children,thresholds,n_boot,seed=42):
    rng=np.random.default_rng(seed); unique,inv=np.unique(children,return_inverse=True)
    groups=[np.flatnonzero(inv==i) for i in range(len(unique))]
    store={str(t):{k:[] for k in ('ap','auroc','recall','specificity','precision','brier')} for t in range(1,4)}
    for _ in range(n_boot):
        idx=np.concatenate([groups[i] for i in rng.integers(0,len(groups),len(groups))])
        res=metrics(y[idx],p[idx],thresholds)['years']
        for t,d in store.items():
            for k,vals in d.items():
                v=res[t].get(k)
                if v is not None: vals.append(v)
    return {t:{k:{'ci95':np.percentile(v,[2.5,97.5]).tolist() if v else None,'valid_replicates':len(v)} for k,v in d.items()} for t,d in store.items()}
