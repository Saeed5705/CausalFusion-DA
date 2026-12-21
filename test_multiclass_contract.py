"""Fast contract tests for the M3FD→FLIR six-class project."""
import json, tempfile, unittest
from pathlib import Path
from PIL import Image
import torch
from data import Pairs
from evaluate import ap_at
from model import Detector

CLASSES=['person','car','motor','bus','truck','light']

class MultiClassContract(unittest.TestCase):
    def test_manifest_loader_accepts_all_six_foreground_ids(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            Image.new('RGB',(64,48)).save(root/'rgb.png')
            Image.new('L',(32,24)).save(root/'ir.png')
            raw=dict(classes=CLASSES,coordinate_system='native_rgb',samples=[dict(
                id='sample',rgb='rgb.png',thermal='ir.png',
                boxes=[[1,1,10,10],[11,1,20,10],[21,1,30,10],[1,11,10,20],[11,11,20,20],[21,11,30,20]],
                labels=[1,2,3,4,5,6])])
            manifest=root/'manifest.json';manifest.write_text(json.dumps(raw))
            ds=Pairs(root,manifest,True,geometry_mode='native_resize')
            rgb,ir,target,key=ds[0]
            self.assertEqual(len(ds.classes),6)
            self.assertEqual(target['labels'].tolist(),[1,2,3,4,5,6])
            self.assertEqual(tuple(rgb.shape[-2:]),tuple(ir.shape[-2:]))

    def test_detector_has_six_foreground_logits_and_classwise_box_regression(self):
        cfg=dict(feature_dim=32,num_classes=7,classes=CLASSES,pretrained=False,
                 trainable_layers=1,min_size=64,max_size=64,nodes=[.25,.5],
                 tau_q=1.,tau_interaction=1.,gate_revision='residual_v2',gate_residual_strength=.25)
        model=Detector(cfg)
        self.assertEqual(model.roi.box_predictor.cls_score.out_features,7)
        self.assertEqual(model.roi.box_predictor.bbox_pred.out_features,28)

    def test_ap_returns_na_for_class_without_ground_truth(self):
        self.assertIsNone(ap_at([],0,.5))

    def test_ap_matches_a_correct_single_detection(self):
        self.assertAlmostEqual(ap_at([(0.95,'frame-1',[0.9])],1,.5),1.0)

if __name__=='__main__':unittest.main(verbosity=2)
