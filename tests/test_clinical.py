"""Synthetic regression tests for the public clinical interfaces."""
import tempfile
import unittest
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import torch
import main
from myopia import clinical
from myopia.models import RiskModel
from myopia.data import file_hash


class ClinicalInterfaces(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        torch.set_num_threads(2)
        torch.manual_seed(42)

    def checkpoint(self, mode='metadata'):
        c = dict(model='metadata_mlp' if mode=='metadata' else 'resnet50', mode=mode,
                 image_size=64, columns=['se_0'], freeze=False, head='C2_individual_logit_increment',
                 mean=[.485,.456,.406], std=[.229,.224,.225], seed=42, loss='bce', specificity=.9,
                 image_root=None, label_dir=str(self.root), batch_size=2, workers=0, extension='as-is',
                 augment='none', amp=False, gamma=2.,alpha=.75,pos_weight=[1.,1.,1.])
        model=RiskModel(c['model'],mode,64,1)
        path=self.root/f'{mode}.pt'
        torch.save(dict(format_version=1,config=c,model_state=model.state_dict(),
                        metadata_stats=None if mode=='fundus' else {'mean':[-3.], 'std':[1.]},
                        thresholds=[.2,.3,.4],epoch=1,label_hashes={'test':'not-the-external-file'}),path)
        return path

    def args(self, command, path, *extra):
        return main.parser().parse_args([command,'--checkpoint',str(path),'--output-dir',str(self.root/'results'),
                                          '--device','cpu','--threads','2',*map(str,extra)])

    def test_metadata_evaluate_and_predict(self):
        ck=self.checkpoint(); before=file_hash(ck)
        df=pd.DataFrame({'eye_id':['A_R','A_L','B_R','C_R'],'se_0':[-5.,-4.,-3.,-2.],
                         'label_y1':[1,0,0,0],'label_y2':[0,1,0,1]})
        f=self.root/'external.csv'; df.to_csv(f,index=False)
        out=clinical.evaluate(self.args('evaluate',ck,'--csv',f,'--bootstrap',5))
        r=json.loads((out/'metrics.json').read_text()); self.assertEqual(r['observed_reversal_eyes'],1)
        self.assertEqual(r['n_children'],3); self.assertEqual(r['years']['3']['n'],0)
        self.assertIsNone(r['macro_ap']); self.assertEqual(r['temporal_violation_rate'],0.)
        self.assertEqual(r['thresholds'],[.2,.3,.4]); self.assertFalse(r['matches_development_split_hashes'])
        unlabeled=self.root/'predict.csv'; df[['eye_id','se_0']].to_csv(unlabeled,index=False)
        p=clinical.predict(self.args('predict',ck,'--csv',unlabeled,'--batch-size',1))
        a=pd.read_csv(out/'predictions.csv'); b=pd.read_csv(p/'predictions.csv')
        np.testing.assert_allclose(a.filter(regex='^prob_'),b.filter(regex='^prob_'),rtol=1e-5,atol=1e-6)
        self.assertNotIn('label_y1',b); self.assertFalse((p/'metrics.json').exists())
        self.assertEqual(file_hash(ck),before)
        p=clinical.predict(self.args('predict',ck,'--eye-id','X_L','--se-0',-5.))
        self.assertEqual(len(pd.read_csv(p/'predictions.csv')),1)

    def test_single_image_and_batch(self):
        ck=self.checkpoint('fundus'); img=self.root/'image.png'
        Image.fromarray(np.full((64,64,3),100,dtype=np.uint8)).save(img)
        p=clinical.predict(self.args('predict',ck,'--image',img,'--eye-id','X_R'))
        f=self.root/'batch.csv'; pd.DataFrame({'eye_id':['X_R'],'img':['image.png']}).to_csv(f,index=False)
        q=clinical.predict(self.args('predict',ck,'--csv',f,'--image-root',self.root))
        np.testing.assert_allclose(pd.read_csv(p/'predictions.csv').filter(regex='^prob_'),pd.read_csv(q/'predictions.csv').filter(regex='^prob_'))
        eval_file=self.root/'external_image.csv'
        pd.DataFrame({'eye_id':['X_R'],'img':['image.png'],'label_y1':[0]}).to_csv(eval_file,index=False)
        ev=clinical.evaluate(self.args('evaluate',ck,'--csv',eval_file,'--image-root',self.root,'--bootstrap',0))
        np.testing.assert_allclose(pd.read_csv(p/'predictions.csv').filter(regex='^prob_'),pd.read_csv(ev/'predictions.csv').filter(regex='^prob_'))
        # Combined models must also restore and use their saved clinical features.
        ck=self.checkpoint('combine')
        p=clinical.predict(self.args('predict',ck,'--image',img,'--eye-id','X_R','--se-0',-5.))
        self.assertEqual(len(pd.read_csv(p/'predictions.csv')),1)

    def test_invalid_input(self):
        c={'mode':'metadata','columns':['se_0']}
        for data in ({'eye_id':['A_R'],'se_0':['']}, {'eye_id':['A_R','A_R'],'se_0':[1,2]},
                     {'eye_id':['A_R'],'se_0':[1],'child_id':['B']},
                     {'eye_id':['A_R'],'se_0':[1],'label_y1':[1]}):
            with self.assertRaises(ValueError): clinical.read_cases(pd.DataFrame(data),c,False)
        with self.assertRaises(ValueError):
            clinical.read_cases(pd.DataFrame({'eye_id':['A_R'],'se_0':[1],'label_y1':[1],'mask_y1':[0]}),c,True)

    def test_locked_test_rejects_changed_csv(self):
        ck=self.checkpoint()
        df=pd.DataFrame({'eye_id':['A_R'],'child_id':['A'],'cohort':['synthetic'],'img':['a.png'],
                         'se_0':[-4.], 'label_y1':[0],'label_y2':[0],'label_y3':[1],
                         'mask_y1':[1],'mask_y2':[1],'mask_y3':[1]})
        df.to_csv(self.root/'test.csv',index=False)
        a=main.parser().parse_args(['test','--checkpoint',str(ck),'--label-dir',str(self.root),'--threads','2','--bootstrap','0'])
        with self.assertRaisesRegex(ValueError,'locked experiment'): main.test(a)

if __name__=='__main__': unittest.main()
