"""One immutable 50x800 ablation job, with epoch-boundary resume and activity checks."""
import argparse
import json
import math
from pathlib import Path
import shutil
import torch
from train import Runner,atomic_save
from agreement import labels
from data import Pairs,validate_disjoint
from diagnose_detection import inspect
from contracts import config_hash,file_hash

class AblationRunner(Runner):
 def make_pseudo(self,teacher,r,t,cfg):return labels(teacher,r,t,cfg)
 def optimize(self,opts):
  cfg=self.cfg;total=cfg['epochs']*cfg['max_steps_per_epoch'];warm=cfg['lr_warmup_steps']
  if self.step<=warm:factor=.05+.95*self.step/max(1,warm)
  else:factor=.1+.9*.5*(1+math.cos(math.pi*min(1.,(self.step-warm)/max(1,total-warm))))
  for opt in (self.main,self.headopt,self.dopt):
   for group in opt.param_groups:group['lr']=cfg['lr']*factor
  return super().optimize(opts)
 def save(self,epoch):
  latest=self.out/'latest.pt'
  # Keep the previous safe epoch when the new one is atomically committed.
  if latest.exists():
   previous=self.out/'previous.pt'
   if previous.exists():previous.unlink()
   # Copy only after ensuring sufficient room; no mutation of latest on a failed copy.
   shutil.copy2(latest,previous)
  super().save(epoch)
  if epoch+1 in self.cfg['milestones']:
   atomic_save(self.out/f'student_epoch_{epoch+1:03d}.pt',dict(config=self.cfg,student=self.student.state_dict(),epoch=epoch,step=self.step))
 def on_epoch_end(self,epoch):
  summary=dict(epoch=epoch+1,step=self.step,variant=self.cfg['variant'],learning_rate=self.main.param_groups[0]['lr'],
   response_guard_disabled=self.buffer.guard_disabled if self.buffer else False,**self.epoch_activity)
  path=self.out/'epoch_summaries.jsonl'
  with path.open('a') as f:f.write(json.dumps(summary)+'\n')
  self.log(dict(event='epoch_summary',**summary))
  if epoch+1 in self.cfg['milestones'] or epoch+1==self.cfg['warmup_epochs']+self.cfg['calibration_epochs']:
   was=self.student.training
   source=Pairs(self.cfg['source_root'],self.cfg['source_manifest'],True,geometry_mode=self.cfg['geometry_mode'])
   result=inspect(self.student,source,self.cfg['device'],self.cfg['source_check_images'],True)
   self.student.train(was)
   (self.out/f'source_fit_epoch_{epoch+1:03d}.json').write_text(json.dumps(result,indent=2))
  history=[json.loads(line) for line in path.read_text().splitlines() if line.strip()]
  begin=self.cfg['warmup_epochs']+self.cfg['calibration_epochs']
  active=[x for x in history if x['epoch']>begin]
  patience=self.cfg['activity_patience_epochs']
  if self.cfg['strict_activity_gate'] and len(active)>=patience and not any(x['accepted']>0 for x in active[-patience:]):
   raise RuntimeError('ACTIVITY BLOCK: no accepted target references in consecutive adaptation epochs; latest safe epoch preserved. Inspect confidence/geometry; do not fill an ablation table as a functioning full method.')

def main():
 p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--stop-after-epoch',type=int);a=p.parse_args()
 cfg=json.loads(Path(a.config).read_text())
 if cfg.get('rpn_pre_nms_top_n_test') != 3200 or cfg.get('rpn_post_nms_top_n_test') != 800:
  raise ValueError('Final run requires explicit RPN inference budget 3200/800 in the run config')
 out=Path(cfg['output']);out.mkdir(parents=True,exist_ok=True)
 source=Pairs(cfg['source_root'],cfg['source_manifest'],True,geometry_mode=cfg['geometry_mode'])
 target=Pairs(cfg['target_root'],cfg['target_train_manifest'],False,geometry_mode=cfg['geometry_mode'])
 if source.classes!=cfg['classes'] or target.classes!=cfg['classes']:
  raise ValueError('Prepared manifest classes do not match the configured ordered taxonomy')
 if len(source)<cfg['max_steps_per_epoch']:
  raise ValueError('Source has fewer samples than the declared steps/epoch. Use a documented sampler; do not silently shorten epochs.')
 test=Pairs(cfg['target_root'],cfg['target_test_manifest'],False,geometry_mode=cfg['geometry_mode']);validate_disjoint(target,test)
 if test.classes!=cfg['classes']: raise ValueError('Target test class order differs from config')
 runner=AblationRunner(cfg);runner.contract_hash=config_hash(cfg)
 if a.stop_after_epoch is not None:
  if not 1<=a.stop_after_epoch<=cfg['epochs']:raise ValueError('Invalid pilot boundary')
  runner.stop_after_epoch=a.stop_after_epoch
 latest=out/'latest.pt'
 if (out/'failure.json').exists() and 'ACTIVITY BLOCK' in json.loads((out/'failure.json').read_text()).get('error',''):
  raise RuntimeError('Existing activity block requires review; not automatically bypassed by resume')
 if latest.exists():
  runner.resume(str(latest))
  if runner.step!=runner.start*cfg['max_steps_per_epoch']:raise ValueError('Checkpoint epoch/step budget mismatch')
  if runner.start>cfg['epochs']:raise ValueError('Checkpoint exceeds suite budget')
  if runner.start==cfg['epochs']:
   (out/'TRAIN_COMPLETE.json').write_text(json.dumps(dict(config_hash=runner.contract_hash,completed_epoch=runner.start,step=runner.step),indent=2))
   print('Training budget already complete');return
 runner.log(dict(event='ablation_contract',variant=cfg['variant'],config_hash=runner.contract_hash,epochs=cfg['epochs'],steps_per_epoch=cfg['max_steps_per_epoch'],seed=cfg['seed'],protocol=cfg['protocol'],agreement=cfg['agreement']))
 if a.stop_after_epoch is not None and runner.start>=a.stop_after_epoch:
  print('Pilot boundary already reached');return
 try:runner.fit(source,target)
 except Exception as e:
  (out/'failure.json').write_text(json.dumps(dict(error=repr(e),context=getattr(runner,'failure_context',{}),checkpoint=str(latest)),indent=2))
  raise
 if a.stop_after_epoch is not None and a.stop_after_epoch<cfg['epochs']:
  print('Pilot prefix complete; full training is not complete');return
 ck=torch.load(latest,map_location='cpu',weights_only=False)
 if ck['epoch']+1!=cfg['epochs'] or ck['step']!=cfg['epochs']*cfg['max_steps_per_epoch']:raise ValueError('Final training budget mismatch')
 (out/'TRAIN_COMPLETE.json').write_text(json.dumps(dict(config_hash=runner.contract_hash,completed_epoch=ck['epoch']+1,step=ck['step']),indent=2))
if __name__=='__main__':main()
