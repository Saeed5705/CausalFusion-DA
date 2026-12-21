"""Raw-class/RPN candidates plus explicitly declared weak-view controls."""
import torch
from torchvision.ops import box_iou
from pilot_candidate_probe import view
from interventions import intervene

@torch.no_grad()
def labels(teacher,r,t,cfg):
 policy=cfg['candidate_policy'];_,clean,diag=view(teacher,r,t,policy)
 def eligible(x):
  return (x['raw_class']>=policy['raw_class_threshold'])&(x['objectness']>=policy['rpn_objectness_threshold'])&(x['scores']>=policy['joint_score_threshold'])
 good=eligible(clean);confidence=clean['scores'].clone();quality=confidence.new_ones(len(confidence))
 mode=cfg['agreement'];views=[]
 if mode!='none':views.append((r.flip(-1),t.flip(-1),True))
 if mode in ('both','rgb'):views.append((intervene(r,0,.15),t,False))
 if mode in ('both','thermal'):views.append((r,intervene(t,3,.15),False))
 for rr,tt,flipped in views:
  _,other,_=view(teacher,rr,tt,policy)
  if not len(clean['boxes']):break
  if not len(other['boxes']):good[:]=False;continue
  bb=other['boxes'].clone()
  if flipped:bb[:,[0,2]]=r.shape[-1]-bb[:,[2,0]]
  iou=box_iou(clean['boxes'],bb);values,indices=iou.max(1)
  mutual=iou.argmax(0)[indices]==torch.arange(len(indices),device=r.device)
  good &= eligible(other)[indices]&mutual&(values>=policy['weak_view_iou'])
  confidence=torch.minimum(confidence,other['scores'][indices]);quality=torch.minimum(quality,values)
 boxes=clean['boxes'][good].detach();c=confidence[good].detach()
 teacher.last_pseudo_diagnostics=dict(accepted=len(boxes),agreement=mode,teacher_views=1+len(views),
  raw_foreground_max=diag['raw_class_max'],rpn_objectness_max=diag['objectness_max'],gamma_max=diag['gamma_max'])
 return boxes,c,(c*quality[good]).detach(),clean['boxes'].detach()
