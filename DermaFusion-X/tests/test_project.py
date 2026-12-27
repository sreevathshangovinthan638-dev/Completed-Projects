import json
import unittest
import numpy as np
import pandas as pd
import torch
from src.dataset import ROOT,FIELDS,MASTER,validate,BINARY
from src.train import restore,encode
from src.vision import transform,read
from src.evaluate import masks,mc,temperature,calibration
from src.prediction import predict,report
from src.image_quality import quality

class ResearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d=pd.read_csv(MASTER)
        cls.run_name='pad_efficientnet_quality_full_42'
        cls.model,cls.prep,cls.state=restore(ROOT/'models/checkpoints'/cls.run_name)

    def test_manifest(self):
        self.assertEqual(len(self.d),15260)
        self.assertEqual(len(validate(self.d)),14405)
        self.assertEqual(self.d.quality.eq('Corrupt').sum(),0)
        self.assertEqual(self.d.duplicate_group.duplicated().sum(),194)

    def test_leak(self):
        d=validate(self.d).copy()
        d.loc[d.groupby('split').head(1).index,'phash']='same'
        with self.assertRaises(ValueError):
            validate(d)

    def test_metadata(self):
        d=self.d
        self.assertEqual(d.metadata_source.eq('ISIC2019').sum(),1860)
        self.assertFalse(d[d.dataset_source=='Melanoma_10000'].metadata_available.any())
        self.assertNotIn('ACK',BINARY)
        self.assertEqual(BINARY['MEL'],1)

    def test_image(self):
        im=read(self.d.image_path.iloc[0])
        self.assertEqual(tuple(transform(im,'efficientnet').shape),(3,224,224))
        self.assertIn(quality(im)['quality'],['Poor','Moderate','Acceptable'])

    def test_missing(self):
        c,_=encode(self.d.head(4),self.prep)
        x=torch.ones(4,self.state['dims'][0])
        q=torch.ones(4,1)
        arr=masks((x,c,q))
        logits=self.model(*arr)
        self.assertEqual(tuple(logits.shape),(4,6))
        self.assertTrue(torch.isfinite(logits).all())
        torch.testing.assert_close(logits,self.model.output(self.model.image(x)))
        mean,var,e=mc(self.model,arr,1.,8)
        np.testing.assert_allclose(mean.sum(1),1,atol=1e-5)
        self.assertTrue((var>0).all() and (e>=0).all())

    def test_calibration(self):
        y=torch.tensor([0,1,0,1])
        z=torch.tensor([[3.,1.],[1.,4.],[2.,1.],[3.,2.]])
        t=temperature(z,y)
        metrics,_=calibration(y.numpy(),(z/t).softmax(1).numpy())
        self.assertLessEqual(metrics['nll'],float(torch.nn.functional.cross_entropy(z,y))+1e-5)

    def test_report(self):
        from pypdf import PdfReader
        r=predict(self.run_name)
        self.assertIn('Grad-CAM++',r['visuals'])
        self.assertTrue(r['values'])
        page=PdfReader(report(r)).pages[0]
        self.assertIn('No clinical validation',page.extract_text())

    def test_cli(self):
        from DermaFusionX_Master import main
        with self.assertRaises(SystemExit) as e:
            main(['--help'])
        self.assertEqual(e.exception.code,0)
        main(['--mode','evaluate','--budget','full'])

    def test_notebook(self):
        from DermaFusionX_Master import verify
        verify()
