"""Build CSV/Markdown/LaTeX from actual locked final metrics; missing stays missing."""
import argparse
import csv
import json
from pathlib import Path
import statistics
from variants import VARIANTS
from contracts import config_hash
FIELDS=['variant','seed','status','epochs','steps','AP50_pct','AP75_pct','AP50_95_pct','precision_pct','recall_pct','F1_pct',
        'per_class_AP50','per_class_AP50_95','classes_without_test_GT','proposal_recall50_pct','accepted_pseudo_objects','target_calibration_events',
        'max_supported_cells','response_guard_disabled_final','agreement','enable_aux','protocol','experiment','gate_revision']

def escape(text):return str(text).replace('\\','\\textbackslash{}').replace('_','\\_').replace('%','\\%').replace('&','\\&')
def collect(root):
 root=Path(root);contract_path=root/'suite_contract.json'
 contract=json.loads(contract_path.read_text()) if contract_path.exists() else None
 rows=[]
 seeds=contract['seeds'] if contract else sorted({int(p.name[4:]) for p in root.glob('seed*') if p.name[4:].isdigit()})
 names=contract['variants'] if contract else list(VARIANTS)
 for seed in seeds:
  for name in names:
   out=root/f'seed{seed}'/name;row=dict.fromkeys(FIELDS,'');row.update(variant=name,seed=seed,status='pending',agreement=VARIANTS[name]['agreement'],enable_aux=VARIANTS[name]['enable_aux'])
   status=out/'status.json'
   if status.exists():row['status']=json.loads(status.read_text())['state']
   epochs=out/'epoch_summaries.jsonl';history=[json.loads(line) for line in epochs.read_text().splitlines() if line.strip()] if epochs.exists() else []
   if history:
    # Last record per completed epoch handles a repeated post-checkpoint diagnostic safely.
    history=list({r['epoch']:r for r in history}.values())
    row.update(accepted_pseudo_objects=sum(x['accepted'] for x in history),target_calibration_events=sum(x['target_calibrations'] for x in history),
      max_supported_cells=max(x['max_supported_cells'] for x in history),response_guard_disabled_final=history[-1]['response_guard_disabled'])
   if (out/'evaluation.json').exists():
    cfg=json.loads((out/'ablation_config.json').read_text());m=json.loads((out/'evaluation.json').read_text())
    if m['config_hash']!=config_hash(cfg) or m['variant']!=name or m['seed']!=seed:raise ValueError(f'Config/variant mismatch: {out}')
    if m['completed_epoch']!=cfg['epochs'] or m['step']!=cfg['epochs']*cfg['max_steps_per_epoch']:raise ValueError('Evaluation budget mismatch')
    if contract and m['manifest_hashes']!=contract['manifest_hashes']:raise ValueError('Dataset contract mismatch')
    row.update(epochs=m['completed_epoch'],steps=m['step'],protocol=m['protocol'],experiment=cfg.get('experiment',''),gate_revision=cfg.get('gate_revision',''))
    for key,field in [('AP50','AP50_pct'),('AP50_95','AP50_95_pct'),('AP75','AP75_pct'),('precision','precision_pct'),('recall','recall_pct'),('f1','F1_pct'),('proposal_recall50','proposal_recall50_pct')]:
     value=float(m[key])
     if not 0<=value<=1:raise ValueError('Metric outside fraction range')
     row[field]=100*value
    row['per_class_AP50']=json.dumps({k:(None if v['AP50'] is None else round(100*v['AP50'],3)) for k,v in m['per_class'].items()})
    row['per_class_AP50_95']=json.dumps({k:(None if v['AP50_95'] is None else round(100*v['AP50_95'],3)) for k,v in m['per_class'].items()})
    row['classes_without_test_GT']=','.join(m.get('classes_without_test_ground_truth',[]))
   rows.append(row)
 return rows

def main():
 p=argparse.ArgumentParser();p.add_argument('--root',default='runs/LLVIP_FLIR_A0_A6_50x800');a=p.parse_args();root=Path(a.root);root.mkdir(parents=True,exist_ok=True)
 rows=collect(root)
 with (root/'ablation_results.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=FIELDS);w.writeheader();w.writerows(rows)
 (root/'ablation_results.json').write_text(json.dumps(rows,indent=2))
 short=['variant','seed','status','AP50_pct','AP75_pct','AP50_95_pct','precision_pct','recall_pct','F1_pct','classes_without_test_GT']
 def val(x):return f'{x:.3f}' if isinstance(x,float) else str(x)
 md=['| '+' | '.join(short)+' |','|'+'|'.join(['---']*len(short))+'|']
 md+=['| '+' | '.join(val(r[k]) for k in short)+' |' for r in rows]
 md+=['','Metrics are percentages. Empty cells are pending/unavailable, not zero. Per-class AP is stored separately. Classes with no test ground truth are NA and excluded from macro mAP. Native-resize results do not claim spatial registration. Single-seed rows have no inferred SD/CI.']
 (root/'ablation_results.md').write_text('\n'.join(md)+'\n')
 tex=['\\begin{tabular}{llrrrrr}','\\hline','Variant & Seed & AP50 & AP50:95 & Precision & Recall & F1 \\\\','\\hline']
 for r in rows:tex.append(' & '.join(escape(val(r[k])) if r[k]!='' else '--' for k in ['variant','seed','AP50_pct','AP50_95_pct','precision_pct','recall_pct','F1_pct'])+' \\\\')
 tex+=['\\hline','\\end{tabular}']
 (root/'ablation_results.tex').write_text('\n'.join(tex)+'\n')
 grouped=[]
 for name in VARIANTS:
  rr=[r for r in rows if r['variant']==name and r['AP50_pct']!='']
  if len(rr)>=2:
   item=dict(variant=name,seeds=[r['seed'] for r in rr],n=len(rr))
   for metric in ['AP50_pct','AP75_pct','AP50_95_pct','precision_pct','recall_pct','F1_pct']:
    item[metric+'_mean']=statistics.mean(r[metric] for r in rr);item[metric+'_sample_SD']=statistics.stdev(r[metric] for r in rr)
   grouped.append(item)
 (root/'multi_seed_summary.json').write_text(json.dumps(grouped,indent=2))
 print('Tables saved:',root/'ablation_results.csv')
if __name__=='__main__':main()
