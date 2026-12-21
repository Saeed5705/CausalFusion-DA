"""Full manifest preflight. Target test annotations remain unopened."""
import argparse,json
from pathlib import Path
from data import Pairs,validate_disjoint

def main():
 p=argparse.ArgumentParser();p.add_argument('--config',default='suite_config.json');a=p.parse_args()
 c=json.loads(Path(a.config).read_text())
 src=Pairs(c['source_root'],c['source_manifest'],True,geometry_mode=c['geometry_mode'])
 tr=Pairs(c['target_root'],c['target_train_manifest'],False,geometry_mode=c['geometry_mode'])
 te=Pairs(c['target_root'],c['target_test_manifest'],False,geometry_mode=c['geometry_mode'])
 if not(src.classes==tr.classes==te.classes==c['classes']):raise ValueError('Class taxonomy/order mismatch')
 validate_disjoint(tr,te)
 source_objects=0
 for i in range(len(src)):
  _,_,y,_=src[i];source_objects+=len(y['boxes'])
 for d in (tr,te):
  for i in range(len(d)):d[i]
 print('M3FD source:',len(src),'pairs;',source_objects,'labeled objects')
 print('FLIR target train:',len(tr),'pairs; annotations hidden')
 print('FLIR held-out test inputs:',len(te),'pairs; annotations not loaded')
 print('Classes:',c['classes'],'; num_classes including background:',c['num_classes'])
 print('Geometry:',c['geometry_mode'],'; registration_verified:',c['registration_verified'])
 print('Preflight passed. Full A0-A6 training is not started by this script.')
if __name__=='__main__':main()
