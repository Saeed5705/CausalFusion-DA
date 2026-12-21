"""Sequential 8-GB-oriented training. No target test labels in training."""
import argparse
from contextlib import contextmanager
from copy import deepcopy
import json
import os
from pathlib import Path
import random
import time
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.ops import box_iou
from data import Pairs
from model import Detector, Discriminator, EPS
from interventions import intervene
from measurement import Scales, ResponseBuffer, measure, calibration, statistics


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

@contextmanager
def resident(model,device):
    model.to(device)
    try: yield model
    finally:
        model.cpu()
        if device.type=='cuda': torch.cuda.empty_cache()

@torch.no_grad()
def pseudo(teacher,r,t,cfg):
    first,_,_=teacher.detect(r,t)
    diagnostics=dict(getattr(teacher,'last_region_diagnostics',{}))
    diagnostics.update(first_detections=len(first['boxes']),gated_score_max=float(first['scores'].max()) if len(first['scores']) else 0.)
    second,_,_=teacher.detect(r.flip(-1),t.flip(-1))
    bb=second['boxes'].clone()
    bb[:,[0,2]]=r.shape[-1]-bb[:,[2,0]]
    if len(first['boxes']) and len(bb):
        iou=box_iou(first['boxes'],bb)
        values,indices=iou.max(1)
        # Reciprocal best matches prevent duplicated second-view references.
        mutual=iou.argmax(0)[indices]==torch.arange(len(indices),device=indices.device)
        good=(first['scores']>=cfg['pseudo_confidence']) & (values>=cfg['pseudo_iou']) & mutual
        good &= second['scores'][indices]>=cfg['pseudo_confidence']
        good &= first['labels']==second['labels'][indices]
    else:
        good=torch.zeros_like(first['scores'],dtype=torch.bool)
        values=torch.zeros_like(first['scores'])
    boxes=first['boxes'][good].detach()
    pseudo_labels=first['labels'][good].detach()
    confidence=first['scores'][good].detach()
    consistency=values[good].detach()
    uncertain=first['boxes'][first['scores']>=cfg['ignore_confidence']].detach()
    diagnostics.update(second_detections=len(second['boxes']),accepted=len(boxes))
    teacher.last_pseudo_diagnostics=diagnostics
    return boxes,pseudo_labels,confidence,confidence*consistency,uncertain


def atomic_save(path,state):
    tmp=path.with_suffix('.tmp')
    torch.save(state,tmp); os.replace(tmp,path)

def to_device(sample,device):
    r,t,y,key=sample
    r,t=r.to(device),t.to(device)
    if y is not None: y={k:v.to(device) for k,v in y.items()}
    return r,t,y,key

def load_one(batch): return batch[0]

class Runner:
    def __init__(self,cfg):
        self.cfg=cfg
        seed_all(cfg['seed'])
        self.device=torch.device(cfg['device'])
        if self.device.type=='cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable. Install matching PyTorch/torchvision CUDA builds or use --device cpu for tests.')
        self.out=Path(cfg['output']); self.out.mkdir(parents=True,exist_ok=True)
        self.student=Detector(cfg).to(self.device)
        self.evaluator=Detector(cfg,evaluator=True).cpu()
        self.teacher=deepcopy(self.student).cpu().eval()
        for p in self.teacher.parameters(): p.requires_grad_(False)
        self.disc=Discriminator().to(self.device)
        heads=set(id(p) for p in self.student.heads.parameters())
        self.main=torch.optim.AdamW([p for p in self.student.parameters() if p.requires_grad and id(p) not in heads],lr=cfg['lr'],weight_decay=cfg['weight_decay'])
        self.headopt=torch.optim.AdamW(self.student.heads.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
        self.dopt=torch.optim.AdamW(self.disc.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
        # Independent evaluator optimizer; no stored CUDA optimizer state while offloaded.
        self.evalopt=torch.optim.SGD([p for p in self.evaluator.parameters() if p.requires_grad],lr=cfg['lr'])
        self.scaler=torch.amp.GradScaler('cuda',enabled=self.device.type=='cuda' and cfg.get('amp_enabled',True))
        self.scales=Scales(); self.buffer=None
        self.start=0; self.step=0
    def on_epoch_end(self,epoch):
        pass
    def source_intervention(self,r,t,step):
        # Keep sampled source augmentation independent of variant-specific RNG use.
        state=random.getstate()
        devices=[self.device.index or 0] if self.device.type=='cuda' else []
        try:
            with torch.random.fork_rng(devices=devices):
                random.seed(self.cfg['seed']+step*101)
                torch.manual_seed(self.cfg['seed']+step*101)
                action=random.randrange(7)
                rr=r if action in (3,4,5,6) else intervene(r,action,random.choice(self.cfg['nodes']))
                tt=t if action in (0,1,2,6) else intervene(t,action,random.choice(self.cfg['nodes']))
                if step%self.cfg['joint_every']==0:
                    rr=intervene(r,random.randrange(3),random.choice(self.cfg['nodes']))
                    tt=intervene(t,random.randrange(3,6),random.choice(self.cfg['nodes']))
            return rr,tt
        finally:
            random.setstate(state)
    def make_pseudo(self,teacher,r,t,cfg):
        return pseudo(teacher,r,t,cfg)
    def amp(self):
        return torch.autocast(device_type=self.device.type,dtype=torch.float16,enabled=self.device.type=='cuda' and self.cfg.get('amp_enabled',True))
    def backward(self,loss,divisor):
        if not torch.isfinite(loss): raise FloatingPointError(f'Non-finite loss at step {self.step}')
        self.scaler.scale(loss/divisor).backward()
    def optimize(self,opts):
        active=[opt for opt in opts if any(p.grad is not None for g in opt.param_groups for p in g['params'])]
        for opt in active:self.scaler.unscale_(opt)
        params=[p for opt in active for g in opt.param_groups for p in g['params'] if p.grad is not None]
        finite=all(bool(torch.isfinite(p.grad).all()) for p in params)
        if finite:
            for opt in active:
                group_params=[p for g in opt.param_groups for p in g['params'] if p.grad is not None]
                norm=torch.nn.utils.clip_grad_norm_(group_params,5.)
                finite=finite and bool(torch.isfinite(norm))
        if not finite:
            if not self.scaler.is_enabled():
                raise FloatingPointError('Non-finite gradients/global norm in FP32; no optimizer was stepped')
            self.scaler.update(new_scale=max(float(self.scaler.get_scale())/2,1.))
            for opt in opts:opt.zero_grad(set_to_none=True)
            self.log(dict(event='gradient_overflow_all_optimizers_skipped',scale=float(self.scaler.get_scale())))
            return False
        for opt in active:self.scaler.step(opt)
        self.scaler.update()
        for opt in opts:opt.zero_grad(set_to_none=True)
        return True
    @torch.no_grad()
    def ema(self,initialize=False):
        sd=self.student.state_dict(); td=self.teacher.state_dict()
        for k,v in td.items():
            src=sd[k].detach().cpu()
            if initialize or k.startswith('heads.') or not v.is_floating_point(): v.copy_(src)
            else: v.mul_(self.cfg['ema']).add_(src,alpha=1-self.cfg['ema'])
        self.teacher.gate_mix=self.student.gate_mix
    def log(self,data):
        data.update(step=self.step,time=time.time())
        print(json.dumps(data),flush=True)
        with (self.out/'training.jsonl').open('a') as f: f.write(json.dumps(data)+'\n')
    def calibrate_scales(self,source,target):
        measurements=[]; stats=[]
        with resident(self.evaluator,self.device) as ev:
            ev.eval()
            with torch.no_grad():
                for i in range(min(len(source),self.cfg['source_calibration_images'])):
                    r,t,y,_=to_device(source[i],self.device)
                    b=y['boxes'][:self.cfg['measurement_objects']]
                    if not len(b): continue
                    # Ensure all six family scales represented using systematic family scheduling.
                    m=measure(ev,r,t,b,self.cfg,joint=True,coordinate=(i%6,self.cfg['nodes'][i%len(self.cfg['nodes'])]))
                    measurements.append(m)
                    stats.extend(statistics(r,t,b).tolist())
                for i in range(min(len(target),self.cfg['source_calibration_images'])):
                    r,t,_,_=to_device(target[i],self.device)
                    # Fixed whole-image statistics from unlabeled target; no annotations required.
                    h,w=r.shape[-2:]
                    stats.extend(statistics(r,t,r.new_tensor([[0,0,w,h]])).tolist())
        self.scales.fit(measurements)
        boundaries=np.median(np.asarray(stats),axis=0).tolist()
        self.buffer=ResponseBuffer(self.cfg,boundaries)
        (self.out/'source_scales_and_cells.json').write_text(json.dumps(dict(scales=self.scales.state,
            boundaries=boundaries,source_images=len(measurements)),indent=2))
        self.log(dict(event='source_scales_frozen',scales=self.scales.state,boundaries=boundaries))
    def local_features(self,r,t,b,grad=False):
        with torch.set_grad_enabled(grad):
            cache=self.student.encode(r,t)
            rb=self.student.original_boxes(b,r,cache)
            _,_,h,g,emb=self.student.predict_regions(cache,rb)
            del cache
        return h,g,emb
    def train_measurement(self,r,t,b,key,domain,w,divisor,transfer_weights=None):
        if not len(b): return
        ids=torch.randperm(len(b),device=b.device)[:self.cfg['measurement_objects']]
        b,w=b[ids],w[ids]
        h,g,_=self.local_features(r,t,b)
        bw=(torch.ones_like(g) if self.cfg.get('gate_revision')=='residual_v2' else g.detach()) if transfer_weights is None else transfer_weights[ids].detach()
        with resident(self.evaluator,self.device) as ev:
            m=measure(ev,r,t,b,self.cfg,joint=self.step%self.cfg['joint_every']==0)
            variance=None
            if self.step%(self.cfg['measurement_every']*8)==0:
                # Repeated stochastic draws at the same family/severity coordinates.
                k,j,a,bb=m['action']
                repeat=measure(ev,r,t,b,self.cfg,joint=self.step%self.cfg['joint_every']==0,action=(k,j,a,bb))
                diffs=[float(((m['single'][c]-repeat['single'][c])/self.scales.state['sk'][c[0]]).square().mean()/2) for c in m['single']]
                variance=float(np.mean(diffs))
        loss=calibration(self.student.heads,h,m,self.scales,self.cfg,w)
        self.backward(loss,divisor)
        self.buffer.add(domain,key,h,statistics(r,t,b),m,self.scales,bw.cpu())
        self.log(dict(event='calibration',domain=domain,loss=float(loss.detach()),
                      repeat_response_variance=variance,objects=len(b),
                      signed_phi_mean=m['phi'].mean().item(),negative_phi_fraction=(m['phi']<0).float().mean().item(),
                      clean_reference_risk=m['risk'].mean().item(),
                      signed_single_response_mean=float(torch.cat(list(m['single'].values())).mean())))
    def adversarial(self,r,t,b,weight,source,divisor,ramp):
        if not len(b) or float(weight.sum())<=0: return
        _,_,emb=self.local_features(r,t,b,grad=True)
        labels=emb.new_full((len(emb),),float(source))
        # D receives its own unscaled objective. Unit GRL + lambda applied once to feature loss.
        dloss=(F.binary_cross_entropy_with_logits(self.disc(emb.detach(),False),labels,reduction='none')*weight).sum()/(weight.sum()+EPS)
        self.backward(dloss,divisor)
        for p in self.disc.parameters(): p.requires_grad_(False)
        adv=(F.binary_cross_entropy_with_logits(self.disc(emb),labels,reduction='none')*weight).sum()/(weight.sum()+EPS)
        self.backward(self.cfg['lambda_adv']*ramp*adv,divisor)
        for p in self.disc.parameters(): p.requires_grad_(True)
    def save(self,epoch):
        state=dict(config=self.cfg,epoch=epoch,step=self.step,student=self.student.state_dict(),
            evaluator=self.evaluator.state_dict(),teacher=self.teacher.state_dict(),disc=self.disc.state_dict(),
            main=self.main.state_dict(),headopt=self.headopt.state_dict(),dopt=self.dopt.state_dict(),
            scaler=self.scaler.state_dict(),scales=self.scales.state,buffer=self.buffer,
            rng=(random.getstate(),np.random.get_state(),torch.get_rng_state()),
            cuda_rng=torch.cuda.get_rng_state_all() if self.device.type=='cuda' else None)
        atomic_save(self.out/'latest.pt',state)
    def resume(self,path):
        state=torch.load(path,map_location='cpu',weights_only=False)
        for key in ('feature_dim','min_size','max_size','nodes','source_root','target_root','classes','num_classes',
                    'source_manifest','target_train_manifest','target_test_manifest','target_eval_manifest','seed','warmup_epochs','calibration_epochs','geometry_mode','protocol','max_steps_per_epoch','gate_revision','gate_residual_strength','experiment','agreement','enable_aux',
                    'rpn_pre_nms_top_n_test','rpn_post_nms_top_n_test'):
            if state['config'].get(key)!=self.cfg.get(key): raise ValueError(f'Resume config mismatch: {key}')
        for key in ('student','evaluator','teacher','disc'):
            getattr(self,key).load_state_dict(state[key])
        for name in ('student','evaluator','teacher','disc'):
            bad=[k for k,v in state[name].items() if v.is_floating_point() and not torch.isfinite(v).all()]
            if bad:raise FloatingPointError(f'Checkpoint {name} contains non-finite weights: {bad[:5]}')
        for key in ('main','headopt','dopt'):
            getattr(self,key).load_state_dict(state[key])
        if self.scaler.is_enabled() and state['scaler']:self.scaler.load_state_dict(state['scaler'])
        self.log(dict(event='resume',completed_epoch=state['epoch']+1,next_epoch=state['epoch']+2,amp_enabled=self.scaler.is_enabled(),precision_revision='fp32_ROI_v1'))
        self.scales=Scales(state['scales']); self.buffer=state['buffer']
        self.step=state['step']; self.start=state['epoch']+1
        random.setstate(state['rng'][0]); np.random.set_state(state['rng'][1]); torch.set_rng_state(state['rng'][2])
        if self.device.type=='cuda' and state['cuda_rng'] is not None:
            torch.cuda.set_rng_state_all(state['cuda_rng'])
    def fit(self,source,target):
        cfg=self.cfg
        source_generator=torch.Generator()
        target_generator=torch.Generator()
        loader=DataLoader(source,batch_size=1,shuffle=True,num_workers=cfg['workers'],collate_fn=load_one,generator=source_generator)
        tloader=DataLoader(target,batch_size=1,shuffle=True,num_workers=cfg['workers'],collate_fn=load_one,generator=target_generator)
        active_steps=min(len(loader),cfg.get('max_steps_per_epoch',0)) if cfg.get('max_steps_per_epoch',0)>0 else len(loader)
        for epoch in range(self.start,min(cfg['epochs'],getattr(self,'stop_after_epoch',cfg['epochs']))):
            source_generator.manual_seed(cfg['seed']+epoch*10000)
            target_generator.manual_seed(cfg['seed']+epoch*10000+5000)
            seed_all(cfg['seed']+epoch*10000)
            self.response_in_window=False
            self.epoch_activity={'pseudo_images':0,'accepted':0,'pseudo_loss_steps':0,'target_calibrations':0,'max_supported_cells':0}
            warm=epoch<cfg['warmup_epochs']
            cal=cfg['warmup_epochs']<=epoch<cfg['warmup_epochs']+cfg['calibration_epochs']
            if not warm and self.scales.state is None: self.calibrate_scales(source,target)
            ramp=0. if warm or cal else min(1.,(epoch-cfg['warmup_epochs']-cfg['calibration_epochs']+1)/cfg['ramp_epochs'])
            self.student.gate_mix=ramp if cfg.get('enable_aux',True) else 0.
            self.teacher.gate_mix=self.student.gate_mix
            ti=iter(tloader)
            if not warm:
                # Teacher is refreshed at warmup boundary, subsequently follows successful student updates.
                if epoch==cfg['warmup_epochs']: self.ema(initialize=True)
            for index,sample in enumerate(loader):
                if index>=active_steps:break
                self.step+=1
                seed_all(cfg['seed']+self.step)
                # Correct divisor for the final incomplete accumulation window.
                group_start=(index//cfg['accumulation'])*cfg['accumulation']
                divisor=min(cfg['accumulation'],active_steps-group_start)
                r,t,y,key=to_device(sample,self.device)
                self.failure_context=dict(epoch=epoch+1,step=self.step,source_image=key,stage='source_clean_forward',amp_enabled=self.scaler.is_enabled())
                self.student.train()
                with self.amp(): loss=self.student.loss(r,t,y)
                self.failure_context['stage']='source_clean_backward'
                self.backward(loss,divisor)
                loss_value=float(loss.detach()); del loss
                # Source robust supervision: equal fixed action budgets, geometry unchanged.
                rr,tt=self.source_intervention(r,t,self.step)
                self.failure_context['stage']='source_robust'
                with self.amp(): robust=self.student.loss(rr,tt,y)
                self.backward(cfg['lambda_robust']*robust,divisor)
                del robust,rr,tt
                if warm:
                    # Train separately initialized neutral evaluator; cycle all four masks.
                    with resident(self.evaluator,self.device) as ev:
                        ev.train(); self.evalopt.zero_grad(set_to_none=True)
                        mask=((0,0),(1,0),(0,1),(1,1))[self.step%4]
                        eloss=ev.loss(r,t,y,coalition=mask)
                        eloss.backward(); torch.nn.utils.clip_grad_norm_(ev.parameters(),5.)
                        self.evalopt.step(); self.evalopt.zero_grad(set_to_none=True)
                        del eloss
                else:
                    try: target_sample=next(ti)
                    except StopIteration: ti=iter(tloader); target_sample=next(ti)
                    tr,tt,_,tkey=to_device(target_sample,self.device)
                    # Current calibration heads are copied directly; only theta uses EMA.
                    self.teacher.heads.load_state_dict({k:v.detach().cpu() for k,v in self.student.heads.state_dict().items()})
                    with resident(self.teacher,self.device) as teacher:
                        b,pseudo_labels,confidence,mw,uncertain=self.make_pseudo(teacher,tr,tt,cfg)
                    if len(b):
                        _,gamma,_=self.local_features(tr,tt,b)
                        w=confidence if cfg.get('gate_revision')=='residual_v2' else confidence*gamma.detach()
                    else: w=confidence
                    self.epoch_activity['pseudo_images']+=1
                    self.epoch_activity['accepted']+=len(b)
                    self.failure_context.update(target_image=tkey,stage='calibration_or_adaptation')
                    self.log(dict(event='pseudo_objects',image=tkey,**getattr(self.teacher,'last_pseudo_diagnostics',dict(accepted=len(b)))))
                    if cfg.get('enable_aux',True) and self.step%cfg['measurement_every']==0:
                        self.train_measurement(r,t,y['boxes'],source.sequence_key(key),'s',
                            r.new_ones(len(y['boxes'])),divisor)
                        if len(b):
                            self.train_measurement(tr,tt,b,target.sequence_key(tkey),'t',mw,divisor,transfer_weights=w)
                            self.epoch_activity['target_calibrations']+=1
                    if ramp>0 and len(b) and cfg['lambda_pseudo']>0:
                        self.student.train()
                        strong_r=intervene(tr,random.randrange(3),random.choice(cfg['nodes']))
                        strong_t=intervene(tt,random.randrange(3,6),random.choice(cfg['nodes']))
                        py={'boxes':b,'labels':pseudo_labels}
                        with self.amp(): pl=self.student.loss(strong_r,strong_t,py,weight=w,uncertain=uncertain)
                        self.epoch_activity['pseudo_loss_steps']+=1
                        self.log(dict(event='target_pseudo_loss',objects=len(b),loss=float(pl.detach())))
                        self.backward(cfg['lambda_pseudo']*ramp*pl,divisor); del pl,strong_r,strong_t
                    if ramp>0:
                        self.student.train()
                        if cfg['lambda_adv']>0 and len(b):
                            _,sg,_=self.local_features(r,t,y['boxes'])
                            sw=torch.ones_like(sg) if cfg.get('gate_revision')=='residual_v2' else sg.detach()
                            self.adversarial(r,t,y['boxes'],sw,True,divisor,ramp)
                            self.adversarial(tr,tt,b,w.detach(),False,divisor,ramp)
                        if cfg['lambda_response']>0:
                            before=self.buffer.error(self.student.heads,self.device)
                            transfer,coverage=self.buffer.transfer(self.student.heads,self.device)
                            self.epoch_activity['max_supported_cells']=max(self.epoch_activity['max_supported_cells'],coverage['occupied_cells'])
                            self.response_in_window |= coverage['occupied_cells']>0 and float(transfer.detach())>0
                            self.backward(cfg['lambda_response']*ramp*transfer,divisor)
                            self.log(dict(event='response_transfer',loss=float(transfer.detach()),guard_mse=before,**coverage))
                    del tr,tt
                if (index+1)%cfg['accumulation']==0 or index+1==active_steps:
                    baseline=self.buffer.error(self.student.heads,self.device) if self.buffer and cfg['lambda_response']>0 else None
                    opts=[self.main] if warm else [self.main,self.headopt,self.dopt]
                    succeeded=self.optimize(opts)
                    if succeeded:self.ema(initialize=warm)
                    after=self.buffer.error(self.student.heads,self.device) if self.buffer and cfg['lambda_response']>0 else None
                    # Predeclared conservative diagnostic rule; no target class annotations.
                    if self.response_in_window and baseline is not None and after is not None and after>max(EPS,baseline)*cfg['response_guard_ratio']:
                        self.buffer.guard_disabled=True
                        self.log(dict(event='response_transfer_disabled',before=baseline,after=after))
                    self.response_in_window=False
                self.log(dict(epoch=epoch+1,phase='warmup' if warm else 'calibration' if cal else 'adaptation',
                    source_loss=loss_value,gate_mix=ramp,
                    peak_cuda_gb=torch.cuda.max_memory_allocated()/2**30 if self.device.type=='cuda' else None))
            self.save(epoch)
            self.on_epoch_end(epoch)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--config',default='config.json'); p.add_argument('--resume')
    p.add_argument('--device',choices=['cuda','cpu']); p.add_argument('--epochs',type=int)
    p.add_argument('--max-steps-per-epoch',type=int);p.add_argument('--output-dir');p.add_argument('--fp32',action='store_true')
    a=p.parse_args(); cfg=json.loads(Path(a.config).read_text())
    if a.device: cfg['device']=a.device
    if a.epochs: cfg['epochs']=a.epochs
    if a.max_steps_per_epoch is not None:cfg['max_steps_per_epoch']=a.max_steps_per_epoch
    if a.output_dir:cfg['output']=a.output_dir
    if a.fp32:cfg['amp_enabled']=False
    cfg['precision_revision']='fp32_ROI_v1'
    if cfg.get('max_steps_per_epoch',0)<0:raise SystemExit('max_steps_per_epoch must be >=0')
    for k in ('source_root','source_manifest','target_root','target_train_manifest'):
        if not cfg[k]: raise SystemExit(f'Fill {k} in {a.config} before training.')
    mode=cfg.get('geometry_mode','registered')
    if mode=='registered' and not cfg['registration_verified']:
        raise SystemExit('Registered mode requires verified registration. Native-resize mode is available in config.json.')
    if mode=='native_resize':
        if cfg.get('protocol')!='unregistered_native_resize_multiclass':raise SystemExit('Native geometry requires its explicit multi-class protocol tag')
        print('PROTOCOL: native thermal images resized to RGB canvas; spatial registration is NOT claimed.',flush=True)
    if cfg['evaluator_refresh_epochs']!=0:
        raise SystemExit('This release uses the paper\'s frozen-evaluator control; evaluator_refresh_epochs must be 0.')
    if cfg['warmup_epochs']<1 or cfg['calibration_epochs']<1:
        raise SystemExit('At least one source and one calibration warmup epoch required.')
    source=Pairs(cfg['source_root'],cfg['source_manifest'],True,geometry_mode=mode)
    target=Pairs(cfg['target_root'],cfg['target_train_manifest'],False,geometry_mode=mode)
    if source.classes != cfg['classes'] or target.classes != cfg['classes']:
        raise SystemExit('Source/target manifest class taxonomy does not match config classes')
    if cfg['target_test_manifest']:
        from data import validate_disjoint
        test=Pairs(cfg['target_root'],cfg['target_test_manifest'],False,geometry_mode=mode)
        validate_disjoint(target,test)
    runner=Runner(cfg)
    (runner.out/'run_config.json').write_text(json.dumps(cfg,indent=2))
    runner.log(dict(event='run_protocol',protocol=cfg.get('protocol'),geometry_mode=mode,registration_verified=cfg['registration_verified'],max_steps_per_epoch=cfg.get('max_steps_per_epoch',0)))
    if a.resume: runner.resume(a.resume)
    try:
        runner.fit(source,target)
    except FloatingPointError as error:
        report=dict(error=str(error),context=getattr(runner,'failure_context',{}),
            last_loss_components=getattr(runner.student,'last_loss_components',{}),
            last_roi_diagnostics=getattr(runner.student,'last_region_diagnostics',{}),
            checkpoint_preserved=str(runner.out/'latest.pt'))
        (runner.out/'numerical_failure.json').write_text(json.dumps(report,indent=2))
        runner.log(dict(event='numerical_failure',**report))
        raise

if __name__=='__main__': main()
