"""Fast local preflight, no training and no target annotation-based tuning."""
import argparse
import json
from pathlib import Path
import shutil
import torch
from data import Pairs,validate_disjoint

def main():
 p=argparse.ArgumentParser();p.add_argument('--config',default='suite_config.json');a=p.parse_args();c=json.loads(Path(a.config).read_text())
 print('Python/PyTorch:',torch.__version__,'CUDA:',torch.cuda.is_available())
 if c['device']=='cuda':
  if not torch.cuda.is_available():raise SystemExit('Activate the already working CUDA environment')
  print('GPU:',torch.cuda.get_device_name(0))
 source=Pairs(c['source_root'],c['source_manifest'],True)
 target=Pairs(c['target_root'],c['target_train_manifest'],False,geometry_mode=c['geometry_mode'])
 test=Pairs(c['target_root'],c['target_test_manifest'],False,geometry_mode=c['geometry_mode']);validate_disjoint(target,test)
 for d,name in ((source,'source'),(target,'target train'),(test,'held-out test inputs')):
  for index in sorted({0,len(d)//2,len(d)-1}):d[index]
  print(name,':',len(d),'pairs')
 if len(source)<800:raise SystemExit('Not enough source pairs for the declared epoch sampling')
 print('Schedule: A0-A6, 50 epochs x 800 iterations = 40,000 per run; 280,000 per seed across 7 variants.')
 print('Protocol:',c['protocol'],'; target labels are hidden during training.')
 print('Source manifests are sampled without replacement within each epoch; only the first 800 of a fresh permutation are used.')
 print('Preflight passed. Full-dataset corruption checks were already part of preparation; this samples paths/shapes, not every file.')
if __name__=='__main__':main()
