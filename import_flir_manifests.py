"""Normalize existing FLIR pair manifests only after registration/coordinate verification."""
import argparse
import json
import math
from pathlib import Path
from PIL import Image
from flir_io import local_path, rows_from
from audit_flir import ROOT, exact_case_file

def convert(root,path,labeled,person_id=None):
    raw=json.loads(Path(path).read_text(encoding='utf-8-sig'))
    rows=rows_from(raw)
    classes=raw.get('classes',raw.get('common_classes',[])) if isinstance(raw,dict) else []
    if person_id is None and isinstance(classes,list):
        matches=[i+1 for i,n in enumerate(classes) if str(n).lower() in ('person','pedestrian')]
        if len(matches)==1:person_id=matches[0]
    out=[];seen_r=set();seen_t=set();ids=set()
    for i,row in enumerate(rows):
        r=local_path(root,row.get('rgb',row.get('rgb_path')))
        t=local_path(root,row.get('thermal',row.get('thermal_path')))
        if not labeled and any(part in ('images_rgb_val','images_thermal_val','video_rgb_test','video_thermal_test') for part in r.parts+t.parts):
            raise ValueError('Target training manifest contains held-out validation/test paths')
        if r in seen_r or t in seen_t:raise ValueError(f'Row {i}: duplicated modality partner')
        seen_r.add(r);seen_t.add(t)
        with Image.open(r) as im:rs=im.size
        with Image.open(t) as im:ts=im.size
        if rs!=ts:raise ValueError(f'Row {i}: RGB{rs} vs thermal{ts}. Register images first; resizing is insufficient.')
        key=str(row.get('id',i))
        if key in ids:raise ValueError(f'Duplicate sample ID: {key}')
        ids.add(key)
        sample=dict(id=key,rgb=r.relative_to(Path(root).resolve()).as_posix(),
                    thermal=t.relative_to(Path(root).resolve()).as_posix())
        if 'sequence_id' in row:sample['sequence_id']=str(row['sequence_id'])
        if labeled:
            if 'boxes' not in row:raise ValueError(f'Row {i}: missing test boxes')
            boxes=row['boxes'];names=row.get('label_names');labels=row.get('labels')
            if names is not None:
                if len(names)!=len(boxes):raise ValueError('label_names count mismatch')
                keep=[str(n).lower() in ('person','pedestrian') for n in names]
            else:
                if person_id is None:raise ValueError('Need class metadata, label_names or --person-id; never assume numeric class semantics')
                if labels is None or len(labels)!=len(boxes):raise ValueError('Test labels missing/mismatched')
                keep=[int(n)==person_id for n in labels]
            if any(row.get(k) for k in ('ignore_boxes','crowd_boxes')):
                raise ValueError('Ignored/crowd objects require an explicit evaluation policy')
            selected=[]
            for b,good in zip(boxes,keep):
                if not good:continue
                if len(b)!=4:raise ValueError('Expected XYXY boxes')
                x1,y1,x2,y2=map(float,b)
                if not all(math.isfinite(v) for v in (x1,y1,x2,y2)) or not(0<=x1<x2<=rs[0] and 0<=y1<y2<=rs[1]):
                    raise ValueError(f'Row {i}: person box outside registered RGB canvas')
                selected.append([x1,y1,x2,y2])
            if 'width' in row and 'height' in row and (row['width'],row['height'])!=rs:
                raise ValueError('Declared annotation dimensions differ from registered canvas')
            sample.update(boxes=selected,labels=[1]*len(selected))
        out.append(sample)
    if not out:raise ValueError('Empty paired manifest')
    return dict(coordinate_system='registered_rgb',classes=['person'],samples=out)

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',default=ROOT)
    p.add_argument('--train');p.add_argument('--test');p.add_argument('--person-id',type=int)
    p.add_argument('--registered',action='store_true');p.add_argument('--boxes-in-registered-rgb',action='store_true')
    p.add_argument('--output-dir',default='manifests');a=p.parse_args()
    if not a.registered or not a.boxes_in_registered_rgb:
        raise SystemExit('Run audit_flir.py and inspect overlays first. Confirm both --registered and --boxes-in-registered-rgb only when true.')
    root=Path(a.root);train=a.train or exact_case_file(root,'flir_train_manifest.JSON')
    test=a.test or exact_case_file(root,'flir_video_test_manifest.JSON')
    # Validate both inputs and overlap before publishing either normalized manifest.
    tr=convert(root,train,False);te=convert(root,test,True,a.person_id)
    trpaths={r[k] for r in tr['samples'] for k in ('rgb','thermal')}
    tepaths={r[k] for r in te['samples'] for k in ('rgb','thermal')}
    if trpaths&tepaths:raise ValueError('Train/video-test image overlap')
    dst=Path(a.output_dir);dst.mkdir(parents=True,exist_ok=True)
    for name,data in [('flir_train_unlabeled.json',tr),('flir_video_test_person.json',te)]:
        out=dst/name;out.write_text(json.dumps(data,indent=2));print(out, len(data['samples']),'pairs')
    print('Set registration_verified=true in config.json after these checks; then run check_data.py.')
if __name__=='__main__':main()
