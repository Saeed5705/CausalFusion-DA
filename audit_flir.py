"""Read-only local FLIR audit. No torch/GPU required. Writes only a report."""
import argparse
from collections import Counter
import json
from pathlib import Path
from flir_io import local_path, rows_from

ROOT=r'E:\saeedwork\FLIR_dataset\FLIR_ADAS_v2'
FOLDERS=('images_rgb_train','images_rgb_val','images_thermal_train','images_thermal_val',
         'video_rgb_test','video_thermal_test')
MANIFESTS=('flir_train_manifest.JSON','flir_video_test_manifest.JSON')

def exact_case_file(folder,name):
    found=[p for p in folder.iterdir() if p.is_file() and p.name.lower()==name.lower()]
    if len(found)!=1: raise FileNotFoundError(f'Expected exactly one {name} in {folder}')
    return found[0]

def summary(p):
    raw=json.loads(p.read_text(encoding='utf-8-sig'))
    out={'file':str(p),'type':type(raw).__name__}
    if isinstance(raw,dict):
        out['keys']=list(raw)
        for key in ('images','annotations','frames','videos','samples','categories'):
            if isinstance(raw.get(key),list):
                out[key+'_count']=len(raw[key])
                if key=='categories': out['categories']=raw[key]
                elif key in ('frames','videos'):
                    out[key+'_example']=raw[key][:1]
        for k in ('classes','common_classes','coordinate_system','dataset'):
            if k in raw: out[k]=raw[k]
    elif isinstance(raw,list): out['count']=len(raw)
    return out,raw

def audit(root,limit=12):
    root=Path(root)
    if not root.is_dir(): raise FileNotFoundError(root)
    report={'root':str(root),'registration_verified':False,'folders':[],'manifests':[]}
    try:
        from PIL import Image
    except ImportError:
        Image=None
        report['dimension_check_note']='Install Pillow: python -m pip install Pillow, then rerun.'
    for name in FOLDERS:
        folder=root/name
        rec={'folder':name,'exists':folder.is_dir()}
        if folder.is_dir():
            children=list(folder.iterdir())
            rec['subdirectories']=[x.name for x in children if x.is_dir()]
            rec['metadata_files']=[x.name for x in children if x.is_file()]
            rec['json_summaries']=[]
            for p in children:
                if p.is_file() and p.suffix.lower()=='.json':
                    try: rec['json_summaries'].append(summary(p)[0])
                    except Exception as e: rec['json_summaries'].append({'file':p.name,'error':str(e)})
            if (folder/'data').is_dir():
                entries=[x for x in (folder/'data').iterdir() if x.is_file()]
                rec['data_file_count']=len(entries)
                rec['data_filename_examples']=[x.name for x in entries[:3]]
        report['folders'].append(rec)
    all_sets=[]
    for name in MANIFESTS:
        rec={'requested':name}
        try:
            path=exact_case_file(root,name);meta,raw=summary(path);rec.update(meta)
            rows=rows_from(raw);rec['pairs']=len(rows)
            rec['first_sample_schema']={k:v for k,v in rows[0].items() if k not in ('boxes','labels','label_names')} if rows else {}
            rec['first_label_names']=rows[0].get('label_names') if rows else None
            rec['first_labels']=rows[0].get('labels') if rows else None
            errors=[];dimensions=[];paths=set();seen_r=set();seen_t=set();duplicates=0;labels=Counter();error_count=0;split_counts=Counter()
            for i,row in enumerate(rows):
                try:
                    rr=local_path(root,row.get('rgb',row.get('rgb_path')))
                    tt=local_path(root,row.get('thermal',row.get('thermal_path')))
                    if rr in seen_r or tt in seen_t: duplicates+=1
                    seen_r.add(rr);seen_t.add(tt);paths.update((str(rr),str(tt)))
                    split_counts[rr.relative_to(root.resolve()).parts[0]]+=1
                    split_counts[tt.relative_to(root.resolve()).parts[0]]+=1
                    if Image is not None and len(dimensions)<limit:
                        with Image.open(rr) as im: rs=im.size
                        with Image.open(tt) as im: ts=im.size
                        dimensions.append({'id':row.get('id',i),'rgb':list(rs),'thermal':list(ts),'equal_size':rs==ts})
                    labels.update(str(v) for v in row.get('label_names',row.get('labels',[])))
                except Exception as e:
                    error_count+=1
                    if len(errors)<20:errors.append({'index':i,'error':str(e)})
            rec.update(path_error_examples=errors,path_error_count=error_count,path_split_counts=dict(split_counts),duplicate_partner_rows=duplicates,
                sampled_dimensions=dimensions,label_histogram=dict(labels),unique_resolved_paths=len(paths))
            all_sets.append(paths)
        except Exception as e: rec['error']=str(e)
        report['manifests'].append(rec)
    if len(all_sets)==2: report['train_video_test_shared_image_paths']=len(all_sets[0]&all_sets[1])
    report['next_checks']=['Temporal pairing and spatial registration are separate.',
        'Equal dimensions do not establish geometric registration.',
        'Confirm test boxes correspond to the registered RGB canvas.',
        'Use video test as final held-out evaluation; keep image val separate.']
    return report

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',default=ROOT)
    p.add_argument('--output',default='flir_audit_report.json');p.add_argument('--sample-pairs',type=int,default=12)
    a=p.parse_args();r=audit(a.root,a.sample_pairs)
    Path(a.output).write_text(json.dumps(r,indent=2),encoding='utf-8')
    print(f'Report saved: {Path(a.output).resolve()}')
    for x in r['manifests']:
        print(x['requested'], 'pairs='+str(x.get('pairs','unknown')), 'error='+str(x.get('error')))
        dims=x.get('sampled_dimensions',[])
        if dims: print('Sampled equal-size pairs:',sum(d['equal_size'] for d in dims),'/',len(dims))
    print('Upload flir_audit_report.json to resolve metadata names, geometry and existing manifest compatibility.')
if __name__=='__main__':main()
