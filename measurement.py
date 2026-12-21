"""Independent frozen evaluator, shared source scales, clustered support buffer."""
import random
from collections import defaultdict, deque
import numpy as np
import torch
import torch.nn.functional as F
from interventions import paired_arms, FAMILIES
from model import EPS

@torch.no_grad()
def measure(evaluator, rgb, thermal, boxes, cfg, joint=True, coordinate=None, action=None):
    evaluator.eval()
    cache = evaluator.encode(rgb, thermal)
    b = evaluator.original_boxes(boxes, rgb, cache)
    cls = [evaluator.fixed_risk(cache,b,mask,False).cpu() for mask in ((0,0),(1,0),(0,1),(1,1))]
    clean = evaluator.fixed_risk(cache,b).cpu()
    phi = torch.stack((.5*(cls[0]-cls[1]+cls[2]-cls[3]),
                       .5*(cls[0]-cls[2]+cls[1]-cls[3])), 1)
    del cache
    if action is not None:
        k,j,a,bb=action
    elif coordinate is None:
        k, j = random.randrange(3), random.randrange(3,6)
        a, bb = random.choice(cfg['nodes']), random.choice(cfg['nodes'])
    else:
        k, a = coordinate
        j, bb = random.randrange(3,6), random.choice(cfg['nodes'])
        if k >= 3:
            j, bb, k, a = k, a, random.randrange(3), random.choice(cfg['nodes'])
    arms = paired_arms(rgb,thermal,k,j,a,bb)
    risks = []
    for rr, tt in arms[1:] if joint else arms[1:3]:
        c = evaluator.encode(rr,tt)
        # Identical deterministic resize + identical fixed ROI references, before NMS.
        risks.append(evaluator.fixed_risk(c,b).cpu())
        del c
    single = {(k,float(a)):risks[0]-clean, (j,float(bb)):risks[1]-clean}
    interaction = risks[2]-risks[0]-risks[1]+clean if joint else None
    # Achieved noise NSR, not the operator parameter; exposure/contrast attenuation exact.
    achieved = {}
    for family,severity,x,y in ((k,a,rgb,arms[1][0]),(j,bb,thermal,arms[2][1])):
        if family == 0:
            metric = 1-float(y.mean()/(x.mean()+EPS))
            expected = .7*severity
        elif family == 1:
            metric = float((y-x).std()/(x.std()+EPS))
            expected = .15*severity
        elif family == 3:
            metric = 1-float(y.std()/(x.std()+EPS))
            expected = .8*severity
        else:
            metric,expected = float('nan'),0.
        achieved[(family,float(severity))] = (metric,expected)
    return dict(phi=phi, risk=clean, single=single, interaction=interaction,
                action=(k,j,float(a),float(bb)), achieved=achieved)

class Scales:
    def __init__(self, state=None):
        self.state = state
    def fit(self, measurements):
        if not measurements:
            raise ValueError('Source calibration has no valid objects')
        phi = torch.cat([x['phi'] for x in measurements]).flatten()
        positive = phi[phi>0]
        single = defaultdict(list)
        joint=[]
        for x in measurements:
            for (k,a),e in x['single'].items(): single[k].extend(e.abs().tolist())
            if x['interaction'] is not None: joint.extend(x['interaction'].abs().tolist())
        if any(k not in single for k in range(6)) or not joint:
            raise ValueError('Calibration must cover every family and joint measurements')
        self.state = dict(su=max(float(positive.mean()) if len(positive) else EPS,EPS),
            sv=max(float(torch.cat([x['risk'] for x in measurements]).mean()),EPS),
            sk=[max(float(np.mean(single[k])),EPS) for k in range(6)],
            si=max(float(np.mean(joint)),EPS))
        return self.state
    def targets(self, m, device):
        s=self.state
        uv=torch.cat((1-torch.exp(-m['phi'].relu()/s['su']),
            torch.exp(-m['risk'][:,None]/s['sv'])),1).to(device)
        single={coord:(e/s['sk'][coord[0]]).to(device) for coord,e in m['single'].items()}
        joint=None if m['interaction'] is None else (m['interaction']/s['si']).to(device)
        return uv,single,joint


def huber(a,b,cfg,weights=None):
    z=F.huber_loss(a.float(),b.float(),reduction='none',delta=cfg['huber_delta'])
    if z.ndim>1: z=z.sum(-1)
    if weights is None: return z.mean() if len(z) else a.sum()*0
    return (z*weights).sum()/(weights.sum()+EPS)

def calibration(heads,h,m,scales,cfg,weights):
    uv, single, joint = scales.targets(m,h.device)
    loss=huber(heads.uv(h.detach()).sigmoid(),uv,cfg,weights)
    values=[huber(heads.single(h,k,a),e,cfg,weights) for (k,a),e in single.items()]
    if values: loss=loss+cfg['lambda_single']*torch.stack(values).mean()
    if joint is not None:
        loss=loss+cfg['lambda_joint']*huber(heads.joint(h,*m['action']),joint,cfg,weights)
    return loss

@torch.no_grad()
def statistics(rgb, thermal, boxes):
    # Fixed observable input statistics at original object regions, never model predictions.
    values=[]
    for b in boxes.cpu().round().long():
        x1,y1,x2,y2=b.tolist()
        patch=torch.cat((rgb[:,max(0,y1):max(y1+1,y2),max(0,x1):max(x1+1,x2)].flatten(),
                         thermal[:,max(0,y1):max(y1+1,y2),max(0,x1):max(x1+1,x2)].flatten()))
        values.append([float(patch.mean()),float(patch.std(unbiased=False)),
                       float(((patch<.02)|(patch>.98)).float().mean())])
    return np.asarray(values).reshape(-1,3)

class ResponseBuffer:
    def __init__(self,cfg,boundaries):
        self.cfg=cfg
        self.boundaries=np.asarray(boundaries)
        self._revision=0;self._se_cache={}
        self.entries=deque(maxlen=cfg['buffer_size'])
        self.guard=deque(maxlen=cfg['buffer_size']//4)
        self.guard_disabled=False
    def add(self,domain,image_id,h,stats,m,scales,weights):
        self._revision=getattr(self,'_revision',0)+1
        self._se_cache={}
        _,single,_=scales.targets(m,'cpu')
        allowed={(int(k),float(a)) for k,a in self.cfg['comparable_coordinates']}
        cells=(stats>self.boundaries).astype(int)
        cells=cells[:,0]+2*cells[:,1]+4*cells[:,2]
        # Image-level split of training-only measurement holdout avoids correlated object leakage.
        import hashlib
        held=int(hashlib.sha256((domain+image_id).encode()).hexdigest()[:8],16)%5==0
        dst=self.guard if held else self.entries
        for coord,e in single.items():
            metric,expected=m['achieved'][coord]
            comparable=coord in allowed and np.isfinite(metric) and abs(metric-expected)<=max(.005,.15*abs(expected))
            for i in range(len(h)):
                # Actual coordinate measurement only; missing coordinates never zero-filled.
                dst.append(dict(domain=domain,image=image_id,h=h[i].detach().cpu(),
                    cell=int(cells[i]),coord=coord,e=float(e[i]),w=float(weights[i]), comparable=comparable))
    def _se(self,entries):
        grouped=defaultdict(list)
        for x in entries: grouped[x['image']].append(x)
        groups=list(grouped.values())
        if len(groups)<2: return float('inf')
        means=[]
        # Sequence IDs may be supplied in manifest to cluster contiguous correlated frames.
        rng=np.random.default_rng(1729)
        for _ in range(self.cfg['bootstrap_draws']):
            rows=[x for i in rng.integers(0,len(groups),len(groups)) for x in groups[i]]
            w=np.asarray([x['w'] for x in rows])
            means.append(float(np.dot(w,[x['e'] for x in rows])/(w.sum()+EPS)))
        return float(np.std(means,ddof=1))
    def transfer(self,heads,device):
        groups=defaultdict(lambda:defaultdict(list))
        for x in self.entries:
            if x['comparable']: groups[(x['cell'],x['coord'])][x['domain']].append(x)
        terms=[]; chis=[]; occupied=0
        for (cell,coord),domains in groups.items():
            s,t=domains.get('s',[]),domains.get('t',[])
            if min(len(s),len(t))<self.cfg['nmin']: continue
            cache_key=(cell,coord)
            if cache_key not in self._se_cache:self._se_cache[cache_key]=(self._se(s),self._se(t))
            se_s,se_t=self._se_cache[cache_key]
            if not np.isfinite(se_s+se_t): continue
            chi=2*min(len(s),len(t))/(len(s)+len(t)+EPS)/(1+se_s**2+se_t**2)
            prototypes=[]
            for rows in (s,t):
                h=torch.stack([x['h'] for x in rows]).to(device)
                w=h.new_tensor([x['w'] for x in rows])
                pred=heads.single(h,*coord)
                prototypes.append((pred*w).sum()/(w.sum()+EPS))
            terms.append(F.huber_loss(prototypes[0],prototypes[1],delta=self.cfg['huber_delta'])*chi)
            chis.append(chi); occupied+=1
        zero=next(heads.parameters()).sum()*0
        loss=torch.stack(terms).sum()/(sum(chis)+EPS) if terms else zero
        return (zero if self.guard_disabled else loss),dict(occupied_cells=occupied,
            measured_entries=len(self.entries),transfer_disabled=self.guard_disabled,
            supported_fraction=occupied/max(len(groups),1),
            measured_response_variance=float(np.var([x['e'] for x in self.entries])) if self.entries else None)
    def error(self,heads,device):
        if not self.guard:return None
        groups=defaultdict(list)
        for x in self.guard:groups[x['coord']].append(x)
        with torch.no_grad():
            total=0.;n=0
            for coord,rows in groups.items():
                h=torch.stack([x['h'] for x in rows]).to(device)
                p=heads.single(h,*coord)
                target=p.new_tensor([x['e'] for x in rows])
                total+=float((p-target).square().sum());n+=len(rows)
        return total/n
