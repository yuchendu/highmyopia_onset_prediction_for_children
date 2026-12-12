from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T
from PIL import Image

META = ('se_0', 'al', 'gender', 'age')
LABELS = ['label_y1', 'label_y2', 'label_y3']
MASKS = ['mask_y1', 'mask_y2', 'mask_y3']


def read_split(path, columns=META):
    d = pd.read_csv(path, dtype={'eye_id': str, 'child_id': str, 'img': str})
    required = {'eye_id', 'child_id', 'img', 'cohort', *columns, *LABELS, *MASKS}
    if d.empty or not required.issubset(d.columns):
        raise ValueError(f'{path}: empty or missing {required-set(d.columns)}')
    if d[['eye_id','child_id','img','cohort',*columns]].isna().any().any():
        raise ValueError(f'{path}: missing required inputs')
    if not d.eye_id.str.endswith(('_R','_L')).all() or not (d.eye_id.str[:-2] == d.child_id).all():
        raise ValueError('Invalid eye/child IDs')
    if d.eye_id.duplicated().any() or d.img.duplicated().any():
        raise ValueError('Duplicate eye or image')
    y = d[LABELS].to_numpy(dtype=float)
    observed = ~np.isnan(y)
    if not np.isin(y[observed], [0,1]).all() or not observed.any(axis=1).all():
        raise ValueError('Invalid annual labels')
    if not np.array_equal(d[MASKS].to_numpy(), observed.astype(int)):
        raise ValueError('Mask/label mismatch')
    if any(((y[:,i]==1)&(y[:,j]==0)).any() for i in range(3) for j in range(i+1,3)):
        raise ValueError('Reversal label')
    if not np.isfinite(d[list(columns)].to_numpy(dtype=float)).all():
        raise ValueError('Non-finite clinical data')
    return d


def assert_disjoint(a,b):
    for col in ('child_id','img'):
        if set(a[col]) & set(b[col]):
            raise ValueError(f'Split leakage: {col}')


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fit_metadata(frame, columns):
    x = frame[list(columns)].to_numpy(dtype=np.float32)
    mean, std = x.mean(0), x.std(0)
    return {'mean': mean.tolist(), 'std': np.where(std<1e-8,1,std).tolist()}


def image_transform(size, mean, std, training=False, augment='mild'):
    ops = [T.Resize((size,size), interpolation=T.InterpolationMode.BICUBIC)]
    if training and augment=='mild':
        ops += [T.RandomRotation(10, interpolation=T.InterpolationMode.BILINEAR),
                T.ColorJitter(brightness=.12,contrast=.12,saturation=.08)]
    return T.Compose([*ops,T.ToTensor(),T.Normalize(mean,std)])


class FundusDataset(Dataset):
    def __init__(self, frame, root, transform, mode, columns, stats, extension):
        self.frame=frame.reset_index(drop=True)
        self.mode,self.transform=mode,transform
        self.paths=[]
        if mode!='metadata':
            if root is None: raise ValueError('--image-root required')
            for name in self.frame.img:
                rel=Path(name.replace('\\','/'))
                if rel.is_absolute() or '..' in rel.parts or ':' in str(rel):
                    raise ValueError(f'Unsafe image path: {name}')
                if extension=='legacy' and name.startswith('images'):
                    rel=Path('hk'+name[6:])
                if extension in ('png','legacy'): rel=rel.with_suffix('.png')
                elif extension=='jpg': rel=rel.with_suffix('.jpg')
                path=Path(root)/rel
                if extension=='auto' and not path.is_file():
                    candidates=[path.with_suffix(s) for s in ('.png','.jpg','.jpeg')]
                    path=next((p for p in candidates if p.is_file()),path)
                self.paths.append(path)
            missing=[str(p) for p in self.paths if not p.is_file()]
            if missing: raise FileNotFoundError(f'{len(missing)} missing images; examples: {missing[:3]}')
        if mode!='fundus':
            x=self.frame[list(columns)].to_numpy(dtype=np.float32)
            self.metadata=torch.tensor((x-np.array(stats['mean'],np.float32))/np.array(stats['std'],np.float32))
        self.labels=torch.tensor(self.frame[LABELS].to_numpy(dtype=np.float32))

    def __len__(self): return len(self.labels)

    def __getitem__(self,i):
        x,m=torch.empty(0),torch.empty(0)
        if self.mode!='metadata':
            with Image.open(self.paths[i]) as im: x=self.transform(im.convert('RGB'))
        if self.mode!='fundus': m=self.metadata[i]
        return x,m,self.labels[i],i


def make_loader(ds,batch_size,workers,training,seed,cuda):
    return DataLoader(ds,batch_size=batch_size,shuffle=training,num_workers=workers,
        pin_memory=cuda,generator=torch.Generator().manual_seed(seed),persistent_workers=workers>0)
