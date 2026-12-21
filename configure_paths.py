"""Set dataset roots in both project configs without touching model settings."""
import argparse,json
from pathlib import Path

def main():
 p=argparse.ArgumentParser();p.add_argument('--m3fd-root',required=True);p.add_argument('--flir-root',required=True)
 p.add_argument('--suite-config',default='suite_config.json');p.add_argument('--single-config',default='config.json');a=p.parse_args()
 for name in (a.suite_config,a.single_config):
  q=Path(name);d=json.loads(q.read_text());d['source_root']=str(Path(a.m3fd_root).expanduser().resolve());d['target_root']=str(Path(a.flir_root).expanduser().resolve())
  q.write_text(json.dumps(d,indent=2),encoding='utf-8');print('Updated roots:',q)
 print('Manifest paths remain relative to this project: manifests/*.json')
if __name__=='__main__':main()
