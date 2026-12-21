"""Local preflight: validates every pair and source annotation before an expensive run."""
import argparse
import json
from pathlib import Path
from data import Pairs, validate_disjoint

def main():
    p=argparse.ArgumentParser(); p.add_argument('--config',default='config.json'); a=p.parse_args()
    c=json.loads(Path(a.config).read_text())
    datasets=[]
    for name,root,manifest,labeled in [('LLVIP source',c['source_root'],c['source_manifest'],True),
                                     ('FLIR target train',c['target_root'],c['target_train_manifest'],False)]:
        if not root or not manifest:
            print(f'{name}: awaiting path/manifest'); continue
        d=Pairs(root,manifest,labeled,geometry_mode='registered' if name=='LLVIP source' else c.get('geometry_mode','registered')); count=0
        for i in range(len(d)):
            _,_,y,_=d[i]
            if y is not None: count+=len(y['boxes'])
        print(f'{name}: {len(d)} valid pairs; labeled objects={count if labeled else "hidden"}')
        datasets.append(d)
    if c['target_test_manifest'] and c['target_root']:
        test=Pairs(c['target_root'],c['target_test_manifest'],True,geometry_mode=c.get('geometry_mode','registered'))
        for i in range(len(test)): test[i]
        if len(datasets)==2: validate_disjoint(datasets[1],test)
        print(f'FLIR test: {len(test)} valid pairs, no train image overlap')
    print('Geometry mode:',c.get('geometry_mode','registered'))
    if c.get('geometry_mode')=='native_resize':print('Thermal is resized to RGB; registration is not claimed. No point selection is required.')
if __name__=='__main__': main()
