import numpy as np
import torch
from torch.nn import functional as F


def masked_loss(logits,labels,kind='bce',pos_weight=None,gamma=2.,alpha=.75):
    mask=torch.isfinite(labels)
    if not mask.any(): raise ValueError('No observed labels in batch')
    safe=torch.where(mask,labels,0.)
    loss=F.binary_cross_entropy_with_logits(logits.float(),safe,reduction='none',
                 pos_weight=pos_weight if kind=='weighted_bce' else None)
    if kind=='focal':
        pt=torch.exp(-loss)
        loss=loss*(1-pt).pow(gamma)*(alpha*safe+(1-alpha)*(1-safe))
    return loss[mask].mean(),int(mask.sum())


def epoch(model,loader,device,loss_cfg,optimizer=None,scaler=None,amp=False):
    training=optimizer is not None
    model.train(training)
    ys,ps,indices=[],[],[]; total=0.; count=0
    with torch.set_grad_enabled(training):
        for x,m,y,i in loader:
            x,m,y=x.to(device),m.to(device),y.to(device)
            if training: optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,enabled=amp):
                logits=model(x,m)
                loss,n=masked_loss(logits,y,**loss_cfg)
            if training:
                scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
            total+=loss.item()*n; count+=n
            ys.append(y.detach().cpu().numpy()); ps.append(logits.detach().float().sigmoid().cpu().numpy()); indices.append(i.numpy())
    order=np.argsort(np.concatenate(indices))
    return total/count,np.concatenate(ys)[order],np.concatenate(ps)[order]
