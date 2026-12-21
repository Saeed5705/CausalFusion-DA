#!/usr/bin/env python
"""Read-only audit of M3FD and FLIR folders before building a multi-class transfer manifest."""
import argparse, json, collections, hashlib
from pathlib import Path
import xml.etree.ElementTree as ET

IMG_EXT={".jpg",".jpeg",".png",".bmp",".tif",".tiff"}
ANN_EXT={".xml",".json",".txt"}

def counts(folder, exts):
    c=collections.Counter()
    for p in folder.rglob("*"):
        if p.is_file() and p.suffix.lower() in exts:
            c[p.suffix.lower()]+=1
    return dict(sorted(c.items()))

def image_inventory(folder):
    files=[p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXT]
    stems=collections.defaultdict(list)
    for p in files: stems[p.stem].append(str(p.relative_to(folder)))
    duplicate={k:v for k,v in stems.items() if len(v)>1}
    return files, duplicate

def xml_audit(files):
    names=collections.Counter(); samples=[]
    for p in files:
        if p.suffix.lower()!=".xml": continue
        try:
            root=ET.parse(p).getroot()
            local=collections.Counter((o.findtext("name") or o.findtext("category") or "UNNAMED").strip() for o in root.findall(".//object"))
            names.update(local)
            if len(samples)<5:
                samples.append({"file":str(p),"root_tag":root.tag,"objects":dict(local),
                                "first_object":ET.tostring(root.find(".//object"),encoding="unicode")[:1200] if root.find(".//object") is not None else None})
        except Exception as e:
            samples.append({"file":str(p),"error":str(e)})
            if len(samples)>=5: break
    return dict(names),samples

def json_audit(files):
    out=[]
    for p in files:
        if p.suffix.lower()!=".json": continue
        try:
            d=json.loads(p.read_text(encoding="utf-8-sig"))
            if isinstance(d,dict):
                cats=d.get("categories")
                if cats is not None:
                    out.append({"file":str(p),"format":"COCO-like","categories":cats,
                                "images":len(d.get("images",[])),"annotations":len(d.get("annotations",[]))})
                else:
                    out.append({"file":str(p),"top_level_keys":list(d)[:40]})
            else: out.append({"file":str(p),"json_type":type(d).__name__})
        except Exception as e: out.append({"file":str(p),"error":str(e)})
        if len(out)>=10: break
    return out

def txt_audit(files):
    out=[]
    for p in files:
        if p.suffix.lower()!=".txt": continue
        try:
            lines=p.read_text(encoding="utf-8-sig",errors="replace").splitlines()
            nonempty=[x.strip() for x in lines if x.strip()]
            out.append({"file":str(p),"line_count":len(lines),"first_lines":nonempty[:8]})
        except Exception as e: out.append({"file":str(p),"error":str(e)})
        if len(out)>=8: break
    return out

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--m3fd",required=True,help="M3FD dataset root containing Annotation, Ir, Vis")
    ap.add_argument("--flir",required=True,help="FLIR dataset root")
    ap.add_argument("--flir-coco",default="",help="Optional FLIR COCO annotation JSON")
    ap.add_argument("--out",default="dataset_audit.json")
    a=ap.parse_args()
    m=Path(a.m3fd); f=Path(a.flir)
    for p in (m/"Annotation",m/"Ir",m/"Vis"):
        if not p.exists(): raise SystemExit(f"Required M3FD directory not found: {p}")
    if not f.exists(): raise SystemExit(f"FLIR root not found: {f}")
    ann=[p for p in (m/"Annotation").rglob("*") if p.is_file() and p.suffix.lower() in ANN_EXT]
    vis,visdup=image_inventory(m/"Vis"); ir,irdup=image_inventory(m/"Ir")
    shared=set(Path(x).stem for x in vis)&set(Path(x).stem for x in ir)
    only_vis=sorted(set(Path(x).stem for x in vis)-set(Path(x).stem for x in ir))
    only_ir=sorted(set(Path(x).stem for x in ir)-set(Path(x).stem for x in vis))
    report={
      "m3fd_root":str(m),"m3fd_annotation_files":len(ann),
      "m3fd_annotation_extensions":counts(m/"Annotation",ANN_EXT),
      "m3fd_vis_images":len(vis),"m3fd_ir_images":len(ir),
      "m3fd_vis_extensions":counts(m/"Vis",IMG_EXT),"m3fd_ir_extensions":counts(m/"Ir",IMG_EXT),
      "m3fd_same_stem_vis_ir":len(shared),"m3fd_vis_without_ir_count":len(only_vis),
      "m3fd_ir_without_vis_count":len(only_ir),"m3fd_vis_without_ir_examples":only_vis[:30],
      "m3fd_ir_without_vis_examples":only_ir[:30],
      "m3fd_duplicate_vis_stems":dict(list(visdup.items())[:20]),
      "m3fd_duplicate_ir_stems":dict(list(irdup.items())[:20]),
      "m3fd_xml_class_histogram":{},"m3fd_xml_examples":xml_audit(ann)[1],
      "m3fd_xml_class_histogram":xml_audit(ann)[0],
      "m3fd_json_examples":json_audit(ann),"m3fd_txt_examples":txt_audit(ann),
      "flir_root":str(f),"flir_file_counts":counts(f,IMG_EXT|ANN_EXT),
      "flir_coco":None
    }
    if a.flir_coco:
        p=Path(a.flir_coco)
        d=json.loads(p.read_text(encoding="utf-8-sig"))
        report["flir_coco"]={"path":str(p),"categories":d.get("categories",[]),
                             "images":len(d.get("images",[])),"annotations":len(d.get("annotations",[]))}
    Path(a.out).write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2))
    print(f"\nSaved audit report: {Path(a.out).resolve()}")

if __name__=="__main__": main()
