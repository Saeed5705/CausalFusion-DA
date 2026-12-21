"""Prepare M3FD six-class source and unlabeled-FLIR target manifests.

Target training annotations are never opened. Target test labels are read only
from the locked video_rgb_test COCO file and exact RGB filename matches.
"""
import argparse, json, math
from collections import Counter, defaultdict
from pathlib import Path
import xml.etree.ElementTree as ET
from PIL import Image
from flir_io import local_path, rows_from

CLASSES = ["person", "car", "motor", "bus", "truck", "light"]
SOURCE_MAP = {"people":"person", "person":"person", "car":"car",
              "motorcycle":"motor", "bus":"bus", "truck":"truck", "lamp":"light"}
TARGET_NAMES = set(CLASSES)


def image_size(path):
    with Image.open(path) as im: return im.size


def m3fd_source(root, xml_origin=1, include_difficult=False):
    root=Path(root).resolve(); ann=root/'Annotation'; vis=root/'Vis'; ir=root/'Ir'
    for p in (ann,vis,ir):
        if not p.is_dir(): raise FileNotFoundError(f'Missing M3FD directory: {p}')
    def inventory(folder):
        out={}
        for p in folder.rglob('*'):
            if p.is_file() and p.suffix.lower() in {'.png','.jpg','.jpeg','.bmp','.tif','.tiff'}:
                if p.stem in out: raise ValueError(f'Duplicate stem {p.stem} in {folder}')
                out[p.stem]=p
        return out
    vi,ii=inventory(vis),inventory(ir)
    if set(vi)!=set(ii):
        raise ValueError(f'M3FD RGB/IR stem mismatch: Vis-only={len(set(vi)-set(ii))}, Ir-only={len(set(ii)-set(vi))}')
    xmls={}
    for xp in ann.rglob('*'):
        if xp.is_file() and xp.suffix.lower()=='.xml':
            if xp.stem in xmls: raise ValueError(f'Duplicate XML annotation stem: {xp.stem}')
            xmls[xp.stem]=xp
    if set(xmls)!=set(vi):
        raise ValueError(f'M3FD XML/image stem mismatch: XML={len(xmls)}, Vis={len(vi)}')
    class_to_id={name:i+1 for i,name in enumerate(CLASSES)}
    rows=[]; hist=Counter(); pair_size_mismatch=0; difficult_count=0
    for stem in sorted(vi):
        rgb_size=image_size(vi[stem]); ir_size=image_size(ii[stem])
        if rgb_size!=ir_size: pair_size_mismatch+=1
        root_xml=ET.parse(xmls[stem]).getroot(); boxes=[]; labels=[]
        for obj in root_xml.findall('object'):
            raw=(obj.findtext('name') or '').strip().lower()
            if raw not in SOURCE_MAP: raise ValueError(f'{xmls[stem]}: unmapped M3FD category {raw!r}; extend the explicit taxonomy rather than silently dropping it')
            name=SOURCE_MAP[raw]
            if obj.findtext('difficult','0')=='1':
                difficult_count+=1
                if not include_difficult:
                    raise ValueError(f'{xmls[stem]} contains difficult={1}; rerun with --include-difficult only if your protocol intends to include them')
            b=obj.find('bndbox')
            if b is None: raise ValueError(f'{xmls[stem]}: object missing bndbox')
            x1,y1,x2,y2=[float(b.findtext(k)) for k in ('xmin','ymin','xmax','ymax')]
            # Pascal-VOC one-based inclusive convention: shift minima only to
            # convert to zero-based half-open XYXY. Explicitly configurable.
            if xml_origin==1: x1-=1; y1-=1
            vals=[x1,y1,x2,y2]
            if not all(math.isfinite(v) for v in vals) or not (0<=x1<x2<=rgb_size[0] and 0<=y1<y2<=rgb_size[1]):
                raise ValueError(f'{xmls[stem]}: invalid/out-of-canvas box {vals} for RGB size {rgb_size}; verify --xml-origin')
            boxes.append(vals); labels.append(class_to_id[name]); hist[name]+=1
        rows.append(dict(id=f'm3fd_{stem}',rgb=vi[stem].relative_to(root).as_posix(),
                         thermal=ii[stem].relative_to(root).as_posix(),boxes=boxes,labels=labels))
    if not rows: raise ValueError('No M3FD paired samples found')
    return dict(dataset='M3FD',classes=CLASSES,coordinate_system='native_rgb',registration_verified=False,
                samples=rows),dict(pairs=len(rows),rgb_ir_size_mismatch_pairs=pair_size_mismatch,
                annotation_objects=dict(hist),annotation_total=sum(hist.values()),difficult_objects=difficult_count,
                xml_origin_option=xml_origin)


def target_train(root, manifest_path):
    root=Path(root).resolve(); raw=json.loads(Path(manifest_path).read_text(encoding='utf-8-sig'))
    rows=rows_from(raw); out=[]; seen_rgb=set();seen_ir=set();ids=set()
    for i,row in enumerate(rows):
        rgb=local_path(root,row.get('rgb',row.get('rgb_path')))
        ir=local_path(root,row.get('thermal',row.get('thermal_path')))
        if any(x in ('images_rgb_val','images_thermal_val','video_rgb_test','video_thermal_test') for x in rgb.parts+ir.parts):
            raise ValueError('Held-out FLIR image found in target adaptation manifest')
        if rgb in seen_rgb or ir in seen_ir: raise ValueError('Duplicate target training modality path')
        seen_rgb.add(rgb);seen_ir.add(ir)
        key=str(row.get('id',i))
        if key in ids: raise ValueError('Duplicate target training ID')
        ids.add(key)
        sample=dict(id=key,rgb=rgb.relative_to(root).as_posix(),thermal=ir.relative_to(root).as_posix())
        if row.get('sequence_id') is not None: sample['sequence_id']=str(row['sequence_id'])
        # Do not read or copy any target-train annotations.
        out.append(sample)
    if not out: raise ValueError('Empty target training manifest')
    return dict(dataset='FLIR',classes=CLASSES,coordinate_system='native_rgb',registration_verified=False,
                protocol='unregistered_native_resize_multiclass',samples=out)


def target_test(root, manifest_path, coco_path):
    root=Path(root).resolve(); raw=json.loads(Path(manifest_path).read_text(encoding='utf-8-sig'))
    rows=rows_from(raw); coco=json.loads(Path(coco_path).read_text(encoding='utf-8-sig'))
    cats={c['id']:c['name'].strip().lower() for c in coco['categories']}
    class_to_id={name:i+1 for i,name in enumerate(CLASSES)}
    image_by_name={}
    for im in coco['images']:
        name=Path(str(im['file_name']).replace('\\','/')).name
        if name in image_by_name: raise ValueError(f'Duplicate COCO image basename: {name}')
        image_by_name[name]=im
    anns=defaultdict(list); counts=Counter()
    for a in coco['annotations']:
        name=cats.get(a['category_id'])
        if name not in TARGET_NAMES: continue
        if a.get('iscrowd',0) or a.get('ignore',0):
            raise ValueError(f"COCO annotation {a.get('id')} has crowd/ignore; explicit ignore policy required")
        x,y,w,h=map(float,a['bbox']); box=[x,y,x+w,y+h]
        if not all(math.isfinite(v) for v in box) or w<=0 or h<=0: raise ValueError(f"Invalid COCO bbox: {a.get('id')}")
        anns[a['image_id']].append((box,class_to_id[name])); counts[name]+=1
    out=[]; seen_rgb=set();seen_ir=set();ids=set(); matched=set()
    for i,row in enumerate(rows):
        rgb=local_path(root,row.get('rgb',row.get('rgb_path')))
        ir=local_path(root,row.get('thermal',row.get('thermal_path')))
        name=rgb.name
        if name not in image_by_name:
            alt=row.get('annotation_name')
            if alt: name=Path(str(alt).replace('\\','/')).name
        if name not in image_by_name: raise ValueError(f'No exact COCO RGB filename match for {rgb.name}')
        if rgb in seen_rgb or ir in seen_ir: raise ValueError('Duplicate target test RGB/IR partner')
        seen_rgb.add(rgb);seen_ir.add(ir)
        im=image_by_name[name]; matched.add(im['id']); w,h=int(im['width']),int(im['height'])
        if image_size(rgb)!=(w,h): raise ValueError(f'COCO dimensions differ from RGB file {rgb}')
        boxes=[];labels=[]
        for box,label in anns.get(im['id'],[]):
            x1,y1,x2,y2=box
            if not (0<=x1<x2<=w and 0<=y1<y2<=h): raise ValueError(f'COCO box outside image: {name} {box}')
            boxes.append(box);labels.append(label)
        key=str(row.get('id',i))
        if key in ids: raise ValueError('Duplicate target test ID')
        ids.add(key)
        seq=im.get('extra_info',{}).get('video_id',row.get('sequence_id'))
        sample=dict(id=key,rgb=rgb.relative_to(root).as_posix(),thermal=ir.relative_to(root).as_posix(),
                    boxes=boxes,labels=labels,width=w,height=h)
        if seq is not None: sample['sequence_id']=str(seq)
        out.append(sample)
    if not out: raise ValueError('Empty target test manifest')
    missing_coco=len(set(im['id'] for im in coco['images'])-matched)
    return dict(dataset='FLIR',classes=CLASSES,coordinate_system='native_rgb',registration_verified=False,
                protocol='unregistered_native_resize_multiclass',samples=out),dict(pairs=len(out),
                test_class_objects=dict(counts),test_class_objects_in_manifest={c:sum(1 for r in out for y in r['labels'] if y==class_to_id[c]) for c in CLASSES},
                coco_images_unmatched_by_pair_manifest=missing_coco)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--m3fd-root',required=True);p.add_argument('--flir-root',required=True)
    p.add_argument('--flir-train-manifest',required=True);p.add_argument('--flir-test-manifest',required=True)
    p.add_argument('--flir-test-coco',required=True);p.add_argument('--output-dir',default='manifests')
    p.add_argument('--xml-origin',type=int,choices=[0,1],default=1)
    p.add_argument('--include-difficult',action='store_true')
    a=p.parse_args(); out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
    src,srcstats=m3fd_source(a.m3fd_root,a.xml_origin,a.include_difficult)
    tr=target_train(a.flir_root,a.flir_train_manifest)
    te,teststats=target_test(a.flir_root,a.flir_test_manifest,a.flir_test_coco)
    train_paths={r[k] for r in tr['samples'] for k in ('rgb','thermal')}
    test_paths={r[k] for r in te['samples'] for k in ('rgb','thermal')}
    if train_paths & test_paths: raise ValueError('FLIR adaptation/test path overlap')
    test_inputs=dict(dataset='FLIR',classes=CLASSES,coordinate_system='native_rgb',registration_verified=False,
                     protocol='unregistered_native_resize_multiclass',
                     samples=[{k:r[k] for k in ('id','rgb','thermal','sequence_id') if k in r} for r in te['samples']])
    for name,data in [('m3fd_train.json',src),('flir_train_unlabeled_multiclass.json',tr),
                      ('flir_video_test_inputs.json',test_inputs),('flir_video_test_multiclass.json',te)]:
        path=out/name;path.write_text(json.dumps(data,indent=2),encoding='utf-8');print(f'{path}: {len(data["samples"])} pairs')
    report=dict(classes=CLASSES,source=srcstats,target_train_pairs=len(tr['samples']),target_test=teststats,
                target_training_annotations_used=False,registration_verified=False,
                note='All six declared classes retained. Target test classes with zero GT objects have AP=NA, not zero.')
    (out/'preparation_report_multiclass.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))

if __name__=='__main__': main()
