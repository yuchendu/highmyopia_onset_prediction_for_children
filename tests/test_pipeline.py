import tempfile
import unittest
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import torch
from PIL import Image
from myopia.data import read_split, assert_disjoint, LABELS
from myopia.engine import masked_loss, epoch
from myopia.models import RiskModel
from myopia.metrics import metrics, select_thresholds
import main

ROOT=Path(__file__).resolve().parents[1]
torch.set_num_threads(2)

class Pipeline(unittest.TestCase):
    def test_local_data_if_available(self):
        paths={s:ROOT/'data/prepared/labels_joint'/f'{s}.csv' for s in ('train','valid','test')}
        if not all(p.is_file() for p in paths.values()):
            self.skipTest('Private study data not distributed')
        data={s:read_split(p) for s,p in paths.items()}
        for a,b in (('train','valid'),('train','test'),('valid','test')):
            assert_disjoint(data[a],data[b])

    def test_masked_loss(self):
        for kind in ('bce','weighted_bce','focal'):
            z=torch.randn(2,3,requires_grad=True); y=torch.tensor([[1.,float('nan'),1.],[0.,0.,float('nan')]])
            loss,n=masked_loss(z,y,kind,torch.tensor([5.,5.,5.]))
            loss.backward(); self.assertEqual(n,4); self.assertTrue(torch.isfinite(z.grad).all())
            self.assertEqual(float(z.grad[0,1]),0.); self.assertEqual(float(z.grad[1,2]),0.)

    def test_encoders(self):
        for name in ('resnet50','densenet121','convnext_tiny'):
            with self.subTest(model=name):
                model=RiskModel(name,'fundus',64,4)
                x=torch.rand(2,3,64,64); m=torch.empty(2,0); z=model(x,m)
                self.assertEqual(z.shape,(2,3)); self.assertTrue((z[:,1:]>=z[:,:-1]).all())
                loss,_=masked_loss(z,torch.tensor([[0.,0.,1.],[1.,1.,1.]])); loss.backward()
                self.assertTrue(torch.isfinite(model.head[-1].weight.grad).all())
                model.eval(); self.assertFalse(model.training); model.train(); self.assertTrue(model.encoder.training)
                del model

    def test_metrics(self):
        y=np.array([[0,0,1],[1,1,1],[0,0,0],[0,1,np.nan]])
        p=np.array([[.1,.2,.8],[.8,.9,.95],[.05,.1,.2],[.1,.8,.9]])
        t=select_thresholds(y,p); r=metrics(y,p,t)
        self.assertEqual(r['temporal_violation_rate'],0.); self.assertEqual(r['macro_ap'],1.)

    def test_image_cli_flow(self):
        # Synthetic image/data ONLY: verify training, selection, reload, and evaluation.
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); labels=root/'labels'; labels.mkdir(); images=root/'images'; images.mkdir()
            for split in ('train','valid','test'):
                rows=[]
                for i,y in enumerate(([0,0,0],[0,1,1],[1,1,1],[0,0,1])):
                    child=f'{split}{i}'; name=f'{child}.png'; Image.fromarray(np.random.default_rng(i).integers(0,256,(64,64,3),dtype=np.uint8)).save(images/name)
                    row=dict(eye_id=child+'_R',child_id=child,cohort='synthetic',img=name,se_0=-3+i/2,al=24,gender=i%2,age=8)
                    row.update({f'label_y{j+1}':v for j,v in enumerate(y)}); row.update({f'mask_y{j+1}':1 for j in range(3)}); rows.append(row)
                pd.DataFrame(rows).to_csv(labels/f'{split}.csv',index=False)
            a=main.parser().parse_args(['train','--label-dir',str(labels),'--image-root',str(images),'--output-dir',str(root/'runs'),'--model','resnet50','--init','random','--image-size','64','--batch-size','2','--epochs','2','--threads','2','--mode','combine'])
            run=main.train(a)
            a=main.parser().parse_args(['test','--checkpoint',str(run/'checkpoints/best.pt'),'--bootstrap','0','--threads','2'])
            r=main.test(a); self.assertEqual(r['temporal_violation_rate'],0.)
            self.assertTrue((run/'test_best/predictions.csv').is_file())

if __name__=='__main__': unittest.main()
