"""Locked class-aware evaluation on FLIR video-test annotations.

Reports AP per class at IoU=.50:.05:.95. Classes with no test GT are NA
and excluded from macro mAP; no target labels are used during training.
"""
import argparse, json
from pathlib import Path
import numpy as np
import torch
from torchvision.ops import box_iou
from data import Pairs,validate_disjoint
from model import Detector
from contracts import config_hash,file_hash


def ap_at(records,total,threshold):
    if total<=0:return None
    matched={};tp=[];fp=[]
    for score,image,ious in sorted(records,key=lambda x:-x[0]):
        used=matched.setdefault(image,set())
        candidates=[(i,float(v)) for i,v in enumerate(ious) if i not in used]
        idx,quality=max(candidates,key=lambda x:x[1]) if candidates else (-1,0.)
        good=quality>=threshold
        if good:used.add(idx)
        tp.append(int(good));fp.append(int(not good))
    if not tp:return 0.
    tp=np.cumsum(tp);fp=np.cumsum(fp);recall=tp/total;precision=tp/np.maximum(tp+fp,1)
    precision=np.maximum.accumulate(precision[::-1])[::-1]
    return float(np.mean([precision[recall>=r].max() if np.any(recall>=r) else 0. for r in np.linspace(0,1,101)]))


def match_class(ious,scores,threshold):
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
    classes=list(cfg['classes']);num_classes=len(classes)+1
    if int(cfg['num_classes'])!=num_classes:raise ValueError('num_classes must equal foreground classes + background')
    build=dict(cfg,pretrained=False);device=cfg['device'];model=Detector(build).to(device);model.load_state_dict(ck['student']);model.eval()
    model.gate_mix=1. if cfg.get('enable_aux',True) else 0.
    test_inputs=Pairs(cfg['target_root'],cfg['target_test_manifest'],False,geometry_mode=cfg['geometry_mode'])
    test=Pairs(cfg['target_root'],cfg['target_eval_manifest'],True,geometry_mode=cfg['geometry_mode'])
    train=Pairs(cfg['target_root'],cfg['target_train_manifest'],False,geometry_mode=cfg['geometry_mode'])
    if test.classes!=classes or test_inputs.classes!=classes or train.classes!=classes:raise ValueError('FLIR manifest class order differs from checkpoint config')
    validate_disjoint(train,test_inputs)
    if [(r['id'],r['rgb'],r['thermal']) for r in test.rows] != [(r['id'],r['rgb'],r['thermal']) for r in test_inputs.rows]:
        raise ValueError('Labeled test manifest does not match the locked test-input manifest')
    records={i:[] for i in range(1,num_classes)};gt_counts={i:0 for i in range(1,num_classes)}
    tp=fp=objects=rec50=rec75=predicted=0
    per_class_counts={name:dict(tp=0,fp=0,gt=0) for name in classes}
    for index in range(len(test)):
        r,t,y,key=test[index];r,t=r.to(device),t.to(device)
        gt=y['boxes'];gl=y['labels'];objects+=len(gt)
        for cls in range(1,num_classes):gt_counts[cls]+=int((gl==cls).sum())
        pred,proposals,size=model.detect(r,t)
        boxes=pred['boxes'].cpu();scores=pred['scores'].cpu();labels=pred['labels'].cpu()
        predicted+=len(boxes)
        for cls in range(1,num_classes):
            pi=(labels==cls).nonzero().flatten();gi=(gl==cls).nonzero().flatten()
            if len(pi):
                ious=box_iou(boxes[pi],gt[gi]) if len(gi) else torch.zeros((len(pi),0))
                records[cls].extend((float(scores[j]),key,row.tolist()) for j,row in zip(pi,ious))
                a,b=match_class(ious,scores[pi],cfg['pr_score_threshold'])
                per_class_counts[classes[cls-1]]['tp']+=a;per_class_counts[classes[cls-1]]['fp']+=b
            per_class_counts[classes[cls-1]]['gt']+=len(gi)
        hh,ww=size
        p=proposals.cpu()*torch.tensor([r.shape[-1]/ww,r.shape[-2]/hh]*2)
        hits=box_iou(gt,p).max(1).values if len(gt) and len(p) else torch.zeros(len(gt))
        rec50+=int((hits>=.5).sum());rec75+=int((hits>=.75).sum())
        if (index+1)%500==0:print(f'Evaluated {index+1}/{len(test)}',flush=True)
    iou_thresholds=np.linspace(.5,.95,10);per_class={};valid50=[];valid95=[];valid75=[]
    for cls,name in enumerate(classes,1):
        n=gt_counts[cls]
        aps=[ap_at(records[cls],n,float(t)) for t in iou_thresholds]
        if n:
            ap50,ap75,ap95=aps[0],aps[5],float(np.mean(aps))
            valid50.append(ap50);valid75.append(ap75);valid95.append(ap95)
        else:ap50=ap75=ap95=None
        per_class[name]=dict(AP50=ap50,AP75=ap75,AP50_95=ap95,ground_truth=n,
                             status='evaluated' if n else 'NA_no_test_ground_truth',
                             precision=None,recall=None,F1=None)
        cc=per_class_counts[name];pr=cc['tp']/(cc['tp']+cc['fp']) if cc['tp']+cc['fp'] else 0.
        re=cc['tp']/cc['gt'] if cc['gt'] else None
        f1=2*pr*re/(pr+re) if re is not None and pr+re else 0. if re is not None else None
        per_class[name].update(precision=pr,recall=re,F1=f1,tp=cc['tp'],fp=cc['fp'])
    if not valid50:raise ValueError('No foreground classes have target-test ground truth; AP cannot be reported')
    total_tp=sum(x['tp'] for x in per_class_counts.values());total_fp=sum(x['fp'] for x in per_class_counts.values())
    total_gt=sum(gt_counts.values());precision=total_tp/(total_tp+total_fp) if total_tp+total_fp else 0.
    recall=total_tp/total_gt if total_gt else 0.;f1=2*precision*recall/(precision+recall) if precision+recall else 0.
    result=dict(variant=cfg.get('variant','A0_full'),seed=cfg['seed'],config_hash=config_hash(cfg),
        manifest_hashes=cfg.get('manifest_hashes'),target_eval_manifest_hash=file_hash(cfg['target_eval_manifest']),experiment=cfg.get('experiment'),
        protocol=cfg['protocol'],geometry_mode=cfg['geometry_mode'],registration_verified=cfg['registration_verified'],
        classes=classes,num_classes=num_classes,completed_epoch=ck['epoch']+1,step=ck['step'],steps_per_epoch=cfg['max_steps_per_epoch'],
        AP50=float(np.mean(valid50)),AP75=float(np.mean(valid75)),AP50_95=float(np.mean(valid95)),
        mAP50=float(np.mean(valid50)),mAP75=float(np.mean(valid75)),mAP50_95=float(np.mean(valid95)),
        per_class=per_class,classes_in_macro_map=[classes[i-1] for i in range(1,num_classes) if gt_counts[i]>0],
        classes_without_test_ground_truth=[classes[i-1] for i in range(1,num_classes) if gt_counts[i]==0],
        precision=precision,recall=recall,f1=f1,tp=total_tp,fp=total_fp,fn=total_gt-total_tp,
        pr_score_threshold=cfg['pr_score_threshold'],pr_iou_threshold=.5,
        proposal_recall50=rec50/objects if objects else None,proposal_recall75=rec75/objects if objects else None,
        objects=objects,images=len(test),predictions=predicted,
        note='Class-aware custom 101-recall-point AP implementation; not claimed as official COCO evaluator. Macro mAP averages classes with at least one target-test GT. Classes with zero GT are reported NA, not zero. Target-test labels are used only for this final evaluation.')
    out=Path(output) if output else Path(checkpoint).parent/'evaluation.json';out.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2));return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--output');a=p.parse_args();run(a.checkpoint,a.output)
