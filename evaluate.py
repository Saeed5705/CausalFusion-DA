"""Locked final person-only evaluation, COCO-style AP plus micro P/R/F1."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torchvision.ops import box_iou
from data import Pairs,validate_disjoint
from model import Detector
from contracts import config_hash,file_hash

def ap_at(records,total,threshold):
 if not total:return None
 matched={};tp=[];fp=[]
 for score,image,ious in sorted(records,key=lambda x:-x[0]):
  used=matched.setdefault(image,set());candidates=[(i,float(v)) for i,v in enumerate(ious) if i not in used]
  idx,quality=max(candidates,key=lambda x:x[1]) if candidates else (-1,0.)
  good=quality>=threshold
  if good:used.add(idx)
  tp.append(int(good));fp.append(int(not good))
 if not tp:return 0.
 tp=np.cumsum(tp);fp=np.cumsum(fp);recall=tp/total;precision=tp/np.maximum(tp+fp,1)
 precision=np.maximum.accumulate(precision[::-1])[::-1]
 return float(np.mean([precision[recall>=r].max() if np.any(recall>=r) else 0. for r in np.linspace(0,1,101)]))

def match(ious,scores,threshold):
 used=set();tp=fp=0
 for index in torch.argsort(scores,descending=True).tolist():
  if float(scores[index])<threshold:continue
  choices=[(j,float(v)) for j,v in enumerate(ious[index]) if j not in used]
  j,v=max(choices,key=lambda x:x[1]) if choices else (-1,0.)
  if v>=.5:tp+=1;used.add(j)
  else:fp+=1
 return tp,fp

@torch.no_grad()
def run(checkpoint,output=None):
 ck=torch.load(checkpoint,map_location='cpu',weights_only=False);cfg=dict(ck['config'])
 if ck['epoch']+1!=cfg['epochs'] or ck['step']!=cfg['epochs']*cfg['max_steps_per_epoch']:
  raise ValueError('Final evaluation requires the exact declared complete training budget')
 build=dict(cfg,pretrained=False);device=cfg['device'];model=Detector(build).to(device);model.load_state_dict(ck['student']);model.eval()
 model.gate_mix=1. if cfg.get('enable_aux',True) else 0.
 test=Pairs(cfg['target_root'],cfg['target_test_manifest'],True,geometry_mode=cfg['geometry_mode'])
 train=Pairs(cfg['target_root'],cfg['target_train_manifest'],False,geometry_mode=cfg['geometry_mode']);validate_disjoint(train,test)
 records=[];objects=rec50=rec75=tp=fp=predicted=0
 for index in range(len(test)):
  r,t,y,key=test[index];r,t=r.to(device),t.to(device);gt=y['boxes'];objects+=len(gt)
  pred,proposals,size=model.detect(r,t);scores=pred['scores'].cpu();boxes=pred['boxes'].cpu();predicted+=len(boxes)
  ious=box_iou(boxes,gt);records.extend((float(s),key,row.tolist()) for s,row in zip(scores,ious))
  a,b=match(ious,scores,cfg['pr_score_threshold']);tp+=a;fp+=b
  hh,ww=size;p=proposals.cpu()*torch.tensor([r.shape[-1]/ww,r.shape[-2]/hh]*2)
  hits=box_iou(gt,p).max(1).values if len(gt) and len(p) else torch.zeros(len(gt))
  rec50+=int((hits>=.5).sum());rec75+=int((hits>=.75).sum())
  if (index+1)%500==0:print(f'Evaluated {index+1}/{len(test)}',flush=True)
 if not objects:raise ValueError('No annotated persons; AP cannot be reported')
 aps=[ap_at(records,objects,float(t)) for t in np.linspace(.5,.95,10)]
 fn=objects-tp;precision=tp/(tp+fp) if tp+fp else 0.;recall=tp/objects
 result=dict(variant=cfg['variant'],seed=cfg['seed'],config_hash=config_hash(cfg),manifest_hashes=cfg['manifest_hashes'],
  experiment=cfg.get('experiment'),gate_revision=cfg.get('gate_revision'),gate_residual_strength=cfg.get('gate_residual_strength'),
  protocol=cfg['protocol'],geometry_mode=cfg['geometry_mode'],registration_verified=cfg['registration_verified'],
  completed_epoch=ck['epoch']+1,step=ck['step'],steps_per_epoch=cfg['max_steps_per_epoch'],
  AP50=aps[0],AP50_95=float(np.mean(aps)),AP75=aps[5],mAP50=aps[0],mAP50_95=float(np.mean(aps)),
  per_class={'person':dict(AP50=aps[0],AP50_95=float(np.mean(aps)),AP75=aps[5])},
  precision=precision,recall=recall,f1=2*precision*recall/(precision+recall) if precision+recall else 0.,
  tp=tp,fp=fp,fn=fn,pr_score_threshold=cfg['pr_score_threshold'],pr_iou_threshold=.5,
  proposal_recall50=rec50/objects,proposal_recall75=rec75/objects,objects=objects,images=len(test),predictions=predicted,
  note='Simple 101-recall-point person-only diagnostic AP; not every official COCO/FLIR ignore/crowd rule. No target-test model/threshold selection. Fractions, not percentages.')
 out=Path(output) if output else Path(checkpoint).parent/'evaluation.json';out.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2));return result
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--output');a=p.parse_args();run(a.checkpoint,a.output)
