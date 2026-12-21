"""Fast local preflight. Does not open target-test annotation content."""
import argparse,json
from pathlib import Path
import torch
from data import Pairs,validate_disjoint

def main():
 p=argparse.ArgumentParser();p.add_argument('--config',default='suite_config.json');a=p.parse_args()
 config_path=Path(a.config).resolve();project=Path(__file__).resolve().parent;c=json.loads(config_path.read_text())
 eval_path=Path(c['target_eval_manifest'])
 if not eval_path.is_absolute():eval_path=project/eval_path
 if not eval_path.is_file():raise SystemExit('Missing labeled target_eval_manifest; run prepare_windows.bat first')
 print('Python/PyTorch:',torch.__version__,'CUDA:',torch.cuda.is_available())
 if c['device']=='cuda':
  if not torch.cuda.is_available():raise SystemExit('Activate your working CUDA environment')
  print('GPU:',torch.cuda.get_device_name(0))
 source=Pairs(c['source_root'],c['source_manifest'],True,geometry_mode=c['geometry_mode'])
 target=Pairs(c['target_root'],c['target_train_manifest'],False,geometry_mode=c['geometry_mode'])
 test=Pairs(c['target_root'],c['target_test_manifest'],False,geometry_mode=c['geometry_mode'])
 validate_disjoint(target,test)
 if source.classes!=c['classes'] or target.classes!=c['classes'] or test.classes!=c['classes']:
  raise SystemExit('Class order mismatch between config and prepared manifests')
 for d,name in ((source,'M3FD source'),(target,'FLIR target train'),(test,'FLIR held-out test inputs')):
  for index in sorted({0,len(d)//2,len(d)-1}):d[index]
  print(name,':',len(d),'pairs')
 if len(source)<c['max_steps_per_epoch']:raise SystemExit('Source has fewer samples than declared steps/epoch')
 print('Classes:',c['classes'],'; detector outputs:',c['num_classes'],'including background')
 print('Schedule: A0-A6, 50 epochs x 800 steps = 40,000 steps/run; 280,000 steps for seven variants, one seed.')
 print('Target train annotations and target test labels are not loaded by this preflight.')
 print('Geometry:',c['geometry_mode'],'; registration_verified:',c['registration_verified'])
 print('Preflight passed. No training was started.')
if __name__=='__main__':main()
