"""Restore person labels from exact RGB COCO filename matches.

Run: python repair_flir_test_labels.py
No torch/GPU required. Does NOT register images or convert thermal coordinates.
The native_rgb output is intentionally refused by the registered-pair trainer.
"""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

ROOT = r'E:\saeedwork\FLIR_dataset\FLIR_ADAS_v2'

def basename(value):
    return str(value).replace('\\','/').rsplit('/',1)[-1]

def repair(manifest, coco):
    rows=manifest.get('samples') if isinstance(manifest,dict) else manifest
    if not isinstance(rows,list) or not rows:
        raise ValueError('Input manifest must contain a nonempty samples list')
    person={c['id'] for c in coco['categories'] if c['name'].lower()=='person'}
    if len(person)!=1:raise ValueError('Expected one explicit person category')
    images={}; image_ids=set()
    for im in coco['images']:
        key=basename(im['file_name'])
        if key in images or im['id'] in image_ids:raise ValueError('Duplicate COCO image name/ID')
        images[key]=im;image_ids.add(im['id'])
    annotations=defaultdict(list)
    for a in coco['annotations']:
        if a['category_id'] not in person:continue
        if a['image_id'] not in image_ids:raise ValueError('Annotation image ID missing from COCO images')
        if a.get('iscrowd') or a.get('ignore'):raise ValueError('Person crowd/ignore annotation needs an explicit evaluation policy')
        annotations[a['image_id']].append(a)
    result=[];seen=set();seen_thermal=set();ids=set();count=0;nonempty=0
    for index,row in enumerate(rows):
        if not isinstance(row,dict):raise ValueError('Invalid manifest row')
        rgb=row.get('rgb',row.get('rgb_path'));thermal=row.get('thermal',row.get('thermal_path'))
        if not rgb or not thermal:raise ValueError(f'Row {index}: RGB/thermal paths missing')
        key=basename(rgb)
        if key not in images:raise ValueError(f'Row {index}: no EXACT COCO filename match for {key}')
        if key in seen or thermal in seen_thermal:raise ValueError(f'Row {index}: duplicated modality partner')
        seen.add(key);seen_thermal.add(thermal)
        im=images[key];w,h=int(im['width']),int(im['height'])
        if ('width' in row and int(row['width'])!=w) or ('height' in row and int(row['height'])!=h):
            raise ValueError(f'Row {index}: manifest RGB dimensions do not match COCO')
        boxes=[]
        for a in annotations[im['id']]:
            x,y,bw,bh=map(float,a['bbox']);b=[x,y,x+bw,y+bh]
            if not all(math.isfinite(v) for v in b) or not(0<=x<x+bw<=w and 0<=y<y+bh<=h):
                raise ValueError(f'Annotation {a.get("id")}: invalid person bbox')
            boxes.append(b)
        fixed=dict(row)
        key_id=str(row.get('id',index))
        if key_id in ids:raise ValueError('Duplicate sample ID')
        ids.add(key_id)
        fixed.update(id=key_id,rgb=rgb,thermal=thermal,width=w,height=h,
                     boxes=boxes,labels=[1]*len(boxes),label_names=['person']*len(boxes))
        video=im.get('extra_info',{}).get('video_id')
        if video is not None:fixed['sequence_id']=str(video)
        result.append(fixed);count+=len(boxes);nonempty+=bool(boxes)
    output=dict(dataset='FLIR',classes=['person'],common_classes=['person'],num_pairs=len(result),
        coordinate_system='native_rgb',registration_verified=False,
        label_provenance='Exact RGB COCO basename matching; XYWH converted to native-RGB XYXY.',
        samples=result)
    stats=dict(pairs=len(result),person_boxes=count,images_with_person=nonempty,
               images_without_person=len(result)-nonempty,
               unmatched_coco_images=len(images)-len(seen),coordinate_system='native_rgb',
               registration_verified=False)
    return output,stats

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',default=ROOT)
    p.add_argument('--manifest');p.add_argument('--coco');p.add_argument('--output')
    a=p.parse_args();root=Path(a.root)
    src=Path(a.manifest) if a.manifest else root/'flir_video_test_manifest.json'
    coco=Path(a.coco) if a.coco else root/'video_rgb_test'/'coco.json'
    out=Path(a.output) if a.output else root/'flir_video_test_person_native.json'
    if out.resolve() in (src.resolve(),coco.resolve()):raise ValueError('Choose a new output path; originals are preserved')
    original=json.loads(src.read_text(encoding='utf-8-sig'))
    labels=json.loads(coco.read_text(encoding='utf-8-sig'))
    fixed,stats=repair(original,labels)
    fixed['source_coco']=str(coco);fixed['source_manifest']=str(src)
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(fixed,indent=2),encoding='utf-8')
    report=out.with_name(out.stem+'_report.json')
    report.write_text(json.dumps(stats,indent=2),encoding='utf-8')
    print(json.dumps(stats,indent=2));print('Saved:',out);print('Report:',report)
    print('Labels restored only. RGB/thermal spatial registration is still pending; do not set registration_verified=true.')

if __name__=='__main__':main()
