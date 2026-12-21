"""LLVIP XML/COCO preparation and explicit FLIR pairing (no guessed frame pairing)."""
import argparse
import csv
import json
from pathlib import Path
import xml.etree.ElementTree as ET
from PIL import Image

EXTS={'.jpg','.jpeg','.png','.bmp','.tif','.tiff'}

def inventory(folder):
    out={}
    for p in folder.rglob('*'):
        if p.suffix.lower() in EXTS:
            if p.stem in out: raise ValueError(f'Duplicate image stem {p.stem}: {folder}')
            out[p.stem]=p
    return out

def write(path,rows):
    if not rows: raise ValueError('No valid paired samples; check paths/split')
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps({'coordinate_system':'registered_rgb','classes':['person'],'samples':rows},indent=2))
    print(f'{path}: {len(rows)} pairs')

def coco_index(path):
    c=json.loads(Path(path).read_text())
    person={x['id'] for x in c['categories'] if x['name'].lower() in ('person','pedestrian','people')}
    if not person: raise ValueError('COCO file has no explicitly named person category')
    anns={}
    for a in c['annotations']:
        if a['category_id'] in person:
            if a.get('iscrowd',0) or a.get('ignore',0):
                raise ValueError('Ignored/crowd person annotations require explicit ignore-region support; do not silently drop.')
            x,y,w,h=a['bbox']
            if w<=0 or h<=0: raise ValueError('Invalid COCO bbox')
            anns.setdefault(a['image_id'],[]).append([x,y,x+w,y+h])
    return {Path(i['file_name'].replace('\\','/')).stem:(i,anns.get(i['id'],[])) for i in c['images']}

def llvip(a):
    root=Path(a.root)
    vr,ir=inventory(root/'visible'/a.split),inventory(root/'infrared'/a.split)
    if set(vr)!=set(ir): raise ValueError('Missing RGB/thermal partners; exact basename pairing required for LLVIP')
    coco=coco_index(a.coco) if a.coco else None
    rows=[]
    for stem in sorted(vr):
        with Image.open(vr[stem]) as im: size=im.size
        with Image.open(ir[stem]) as im:
            if im.size!=size: raise ValueError(f'{stem}: dimensions differ')
        if coco is not None:
            if stem not in coco: raise ValueError(f'{stem}: absent from COCO file')
            _,boxes=coco[stem]
        else:
            ann=root/'Annotations'/f'{stem}.xml'
            if not ann.exists(): raise FileNotFoundError(ann)
            tree=ET.parse(ann).getroot(); boxes=[]
            for obj in tree.findall('object'):
                if obj.findtext('name','').lower() not in ('person','pedestrian','people'): continue
                if obj.findtext('difficult','0')=='1':
                    raise ValueError(f'{ann}: difficult objects need explicit ignore-region policy')
                b=obj.find('bndbox')
                vals=[float(b.findtext(k)) for k in ('xmin','ymin','xmax','ymax')]
                # Conventional Pascal VOC 1-based inclusive -> zero-based half-open XYXY.
                if a.xml_origin==1: vals[0]-=1; vals[1]-=1
                boxes.append(vals)
        rows.append({'id':stem,'rgb':vr[stem].relative_to(root).as_posix(),
            'thermal':ir[stem].relative_to(root).as_posix(),'boxes':boxes,'labels':[1]*len(boxes)})
    write(Path(a.output),rows)

def flir(a):
    root=Path(a.root)
    # CSV has rgb,thermal,annotation_name[,id,sequence_id]. Explicit verified frame map.
    mapping=list(csv.DictReader(Path(a.pairs).open(newline='')))
    ci=coco_index(a.coco) if a.coco and a.split=='test' else None
    if a.split=='test' and ci is None: raise ValueError('--coco required for labeled test')
    rows=[]
    for i,p in enumerate(mapping):
        rgb,thermal=p['rgb'],p['thermal']
        with Image.open(root/rgb) as im: size=im.size
        with Image.open(root/thermal) as im:
            if im.size!=size: raise ValueError(f'{rgb}: registered equal-size input required')
        row={'id':p.get('id') or str(i),'rgb':rgb,'thermal':thermal}
        if p.get('sequence_id'): row['sequence_id']=p['sequence_id']
        if ci is not None:
            stem=Path(p['annotation_name'].replace('\\','/')).stem
            if stem not in ci: raise ValueError(f'{stem}: no matching COCO image')
            meta,boxes=ci[stem]
            if (meta['width'],meta['height'])!=size: raise ValueError('Annotations are not in registered RGB coordinates')
            row.update(boxes=boxes,labels=[1]*len(boxes))
        # Unlabeled train JSON contains no target annotations, even if --coco is supplied.
        rows.append(row)
    write(Path(a.output),rows)

def main():
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest='command',required=True)
    l=sub.add_parser('llvip'); l.add_argument('--root',default=r'E:\saeedwork\LLVIP\LLVIP')
    l.add_argument('--split',choices=['train','test'],default='train'); l.add_argument('--coco')
    l.add_argument('--xml-origin',type=int,choices=[0,1],default=1)
    l.add_argument('--output',default='manifests/llvip_train.json'); l.set_defaults(func=llvip)
    f=sub.add_parser('flir'); f.add_argument('--root',required=True); f.add_argument('--pairs',required=True)
    f.add_argument('--coco'); f.add_argument('--split',choices=['train','test'],required=True)
    f.add_argument('--output',required=True); f.set_defaults(func=flir)
    a=p.parse_args(); a.func(a)
if __name__=='__main__': main()
