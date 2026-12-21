"""Prepare LLVIP source and native FLIR training/evaluation manifests in one command."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from PIL import Image
from prepare import llvip
from flir_io import local_path,rows_from
from audit_flir import exact_case_file
from repair_flir_test_labels import repair

def prepare_native(root,raw):
    root=Path(root).resolve();rows=rows_from(raw);out=[];seen_r=set();seen_t=set();ids=set()
    for i,row in enumerate(rows):
        r,t=(local_path(root,row[k]) for k in ('rgb','thermal'))
        if any(p in ('images_rgb_val','images_thermal_val','video_rgb_test','video_thermal_test') for p in r.parts+t.parts):
            raise ValueError('Held-out path in target training manifest')
        if r in seen_r or t in seen_t:raise ValueError('Duplicate modality partner')
        seen_r.add(r);seen_t.add(t)
        key=str(row.get('id',i))
        if key in ids:raise ValueError('Duplicate ID')
        ids.add(key)
        for p in (r,t):
            with Image.open(p) as im:im.verify()
        import re
        m=re.search(r'video-(.+?)-frame-',r.name)
        sample=dict(id=key,rgb=r.relative_to(root).as_posix(),thermal=t.relative_to(root).as_posix())
        if m:sample['sequence_id']=m.group(1)
        # Deliberately do not read/copy target training boxes, labels or label_names.
        out.append(sample)
    if not out:raise ValueError('Empty training manifest')
    return dict(classes=['person'],coordinate_system='native_rgb',registration_verified=False,
                protocol='unregistered_native_resize_person_only',samples=out)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',default='config.json')
    p.add_argument('--source-format',choices=['xml','coco'],default='xml')
    p.add_argument('--xml-origin',type=int,choices=[0,1],default=1);a=p.parse_args()
    config_path=Path(a.config).resolve();c=json.loads(config_path.read_text());base=config_path.parent
    def output(value):
        q=Path(value);return q if q.is_absolute() else base/q
    source=Path(c['source_root']);target=Path(c['target_root'])
    if c.get('geometry_mode')!='native_resize':raise SystemExit('This preparer is for config.json native_resize mode')
    # Validate FLIR inputs before preparing source output. Native source datasets are untouched.
    train=exact_case_file(target,'flir_train_manifest.json');test=exact_case_file(target,'flir_video_test_manifest.json')
    tr=prepare_native(target,json.loads(train.read_text(encoding='utf-8-sig')))
    rawtest=json.loads(test.read_text(encoding='utf-8-sig'))
    coco=target/'video_rgb_test/coco.json'
    te,stats=repair(rawtest,json.loads(coco.read_text(encoding='utf-8-sig')))
    # Relocate old workstation paths and verify referenced test image files.
    for row in te['samples']:
        for k in ('rgb','thermal'):row[k]=local_path(target,row[k]).relative_to(target.resolve()).as_posix()
    trainpaths={r[k] for r in tr['samples'] for k in ('rgb','thermal')}
    testpaths={r[k] for r in te['samples'] for k in ('rgb','thermal')}
    if trainpaths&testpaths:raise ValueError('Target train/test image overlap')
    srcout=output(c['source_manifest'])
    llvip(SimpleNamespace(root=str(source),split='train',coco=str(source/'COCO_annotations/llvip_train.JSON') if a.source_format=='coco' else None,
        xml_origin=a.xml_origin,output=str(srcout)))
    for key,data in (('target_train_manifest',tr),('target_test_manifest',te)):
        dest=output(c[key]);dest.parent.mkdir(parents=True,exist_ok=True);dest.write_text(json.dumps(data,indent=2))
        print(dest,len(data['samples']),'pairs')
    report=dict(protocol=c['protocol'],geometry_mode='native_resize',registration_verified=False,
        source_manifest=str(srcout),target_training_pairs=len(tr['samples']),test_labels=stats,
        target_annotations_used_for_training=False,point_selection_required=False)
    (base/'preparation_report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
    print('Next: python train.py --config config.json')
if __name__=='__main__':main()
