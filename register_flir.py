"""Training-only correspondence calibration; validated homography application.

A homography is an approximation. This tool never certifies all FLIR cameras
from one pair, never fits target test frames, and never silently drops test boxes.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import cv2
import numpy as np
from flir_io import local_path, rows_from
from audit_flir import ROOT


def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def save(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,indent=2),encoding='utf-8')
def load_image(path):
    # imdecode handles Windows Unicode paths more reliably than cv2.imread.
    im=cv2.imdecode(np.fromfile(str(path),dtype=np.uint8),cv2.IMREAD_COLOR)
    if im is None:raise ValueError(f'Unreadable image: {path}')
    return im

def video_id(path):
    m=re.search(r'video-(.+?)-frame-',str(path))
    if not m:raise ValueError('Expected explicit FLIR video ID in filename')
    return m.group(1)

def project(points,H):
    points=np.asarray(points,dtype=np.float64).reshape(-1,2)
    hom=np.column_stack((points,np.ones(len(points))))@np.asarray(H).T
    if (np.abs(hom[:,2])<1e-8).any() or not np.isfinite(hom).all() or hom[:,2].min()*hom[:,2].max()<=0:
        raise ValueError('Invalid projective coordinates')
    return hom[:,:2]/hom[:,2:]


def selection_points(records,row,profile,role,edit_pairs):
    """Retain non-selected correspondences without modifying the saved records."""
    if not edit_pairs:return [[],[]],None
    matches=[x for x in records if x['rgb']==row['rgb'] and x['thermal']==row['thermal']]
    if len(matches)!=1:raise ValueError('Editing requires exactly one existing matching frame')
    old=matches[0]
    if old['profile']!=profile or old['role']!=role:raise ValueError('Profile/role differ from saved frame')
    if len(old['rgb_points'])!=len(old['thermal_points']):raise ValueError('Corrupt point record')
    drop={int(x.strip())-1 for x in edit_pairs.split(',')}
    n=len(old['rgb_points'])
    if not drop or min(drop)<0 or max(drop)>=n:raise ValueError('Use saved point IDs between 1 and the existing point count')
    kept=[i for i in range(n) if i not in drop]
    return [[list(old[k][i]) for i in kept] for k in ('rgb_points','thermal_points')],old

def select(a):
    root=Path(a.root);row=rows_from(read(a.manifest))[a.index]
    rp,tp=local_path(root,row['rgb']),local_path(root,row['thermal'])
    if 'images_rgb_train' not in rp.parts or 'images_thermal_train' not in tp.parts:
        raise ValueError('Control points may be selected only from image TRAIN inputs; never target test/val')
    r,t=load_image(rp),load_image(tp)
    scales=[min(600/im.shape[1],600/im.shape[0]) for im in (r,t)]
    views=[cv2.resize(im,None,fx=s,fy=s) for im,s in zip((r,t),scales)]
    offset=views[0].shape[1]+20
    point_path=Path(a.output)
    initial_records=read(point_path) if point_path.exists() else []
    points,old_record=selection_points(initial_records,row,a.profile,a.role,a.edit_pairs)
    if old_record is not None:print(f'Editing: retaining {len(points[0])} pairs; add replacements. Display IDs are renumbered.')
    win='RGB left / thermal right - static points only'
    def mouse(event,x,y,flags,param):
        if event!=cv2.EVENT_LBUTTONDOWN:return
        expected=0 if len(points[0])==len(points[1]) else 1
        side=0 if x<views[0].shape[1] else 1 if x>=offset else -1
        if side!=expected:return
        xx=x if side==0 else x-offset
        if 0<=xx<views[side].shape[1] and 30<=y<views[side].shape[0]+30:
            points[side].append([xx/scales[side],(y-30)/scales[side]])
    cv2.namedWindow(win);cv2.setMouseCallback(win,mouse)
    print('Click a fixed landmark in RGB, then the SAME landmark in thermal.')
    print('Use >=8 correspondences spread across the overlapping scene. Avoid moving cars/people.')
    print('S = save; U = undo last click; Q/Esc = quit without saving.')
    try:
        while True:
            canvas=np.zeros((max(v.shape[0] for v in views)+30,offset+views[1].shape[1],3),np.uint8)
            for side,(view,s) in enumerate(zip(views,scales)):
                xoff=0 if side==0 else offset
                canvas[30:30+view.shape[0],xoff:xoff+view.shape[1]]=view
                for i,p in enumerate(points[side]):
                    pos=(int(p[0]*s)+xoff,int(p[1]*s)+30)
                    cv2.circle(canvas,pos,5,(0,255,0),2);cv2.putText(canvas,str(i+1),pos,cv2.FONT_HERSHEY_SIMPLEX,.5,(0,255,255),1)
            msg=f'{a.role}: {len(points[1])} pairs; click '+('RGB' if len(points[0])==len(points[1]) else 'THERMAL')
            cv2.putText(canvas,msg,(8,21),cv2.FONT_HERSHEY_SIMPLEX,.6,(255,255,255),1)
            cv2.imshow(win,canvas);key=cv2.waitKey(30)&255
            if key in (27,ord('q')):return
            if key==ord('u'):
                if len(points[0])>len(points[1]):points[0].pop()
                elif points[1]:points[1].pop()
            if key==ord('s'):
                if len(points[0])!=len(points[1]) or len(points[0])<8:
                    print('Need at least 8 complete correspondences');continue
                record=dict(profile=a.profile,role=a.role,source_split='unlabeled_target_training_inputs',
                    rgb=row['rgb'],thermal=row['thermal'],rgb_video_id=video_id(row['rgb']),
                    thermal_video_id=video_id(row['thermal']),rgb_size=[r.shape[1],r.shape[0]],
                    thermal_size=[t.shape[1],t.shape[0]],rgb_points=points[0],thermal_points=points[1])
                path=Path(a.output);records=read(path) if path.exists() else []
                if old_record is not None:
                    matches=[i for i,x in enumerate(records) if x['rgb']==record['rgb']]
                    if len(matches)!=1 or records[matches[0]]!=old_record:
                        raise ValueError('Saved record changed since editor opened; reopen it')
                    import shutil,time
                    backup=path.with_name(path.stem+f'.backup_{time.time_ns()}.json')
                    shutil.copy2(path,backup)
                    records[matches[0]]=record
                    print('Backup:',backup)
                else:
                    if any(x['rgb']==record['rgb'] for x in records):
                        raise ValueError('Frame already recorded; use --edit-pairs to correct selected points')
                    records.append(record)
                save(path,records);print('Saved',path);return
    finally:cv2.destroyAllWindows()

def fit_records(records,profile,median_limit=3.,p95_limit=8.):
    selected=[x for x in records if x['profile']==profile]
    cal=[x for x in selected if x['role']=='calibration'];val=[x for x in selected if x['role']=='validation']
    if len(cal)<2 or len(val)<2:raise ValueError('Need >=2 calibration frames AND >=2 distinct held-out validation frames')
    if len({x['rgb'] for x in selected})!=len(selected):raise ValueError('Calibration/validation frame overlap')
    geometry={(tuple(x['rgb_size']),tuple(x['thermal_size'])) for x in selected}
    if len(geometry)!=1:raise ValueError('Mixed camera geometry; use separate profiles')
    for x in selected:
        if x.get('source_split')!='unlabeled_target_training_inputs':raise ValueError('Test/val split leakage')
        if 'images_rgb_train' not in Path(x['rgb'].replace('\\','/')).parts or 'images_thermal_train' not in Path(x['thermal'].replace('\\','/')).parts:
            raise ValueError('Fitting must use target TRAIN images only')
        src=np.asarray(x['rgb_points'],dtype=float);dst=np.asarray(x['thermal_points'],dtype=float)
        if src.shape!=dst.shape or src.ndim!=2 or src.shape[1]!=2 or len(src)<8:raise ValueError('Need >=8 paired points per frame')
        for pts,size in ((src,x['rgb_size']),(dst,x['thermal_size'])):
            if not np.isfinite(pts).all() or (pts<0).any() or (pts>=np.asarray(size)).any():raise ValueError('Control points outside image')
            spread=np.ptp(pts,axis=0)/np.asarray(size)
            if (spread<.25).any():raise ValueError('Points too concentrated; cover >25% of width AND height')
    src=np.concatenate([x['rgb_points'] for x in cal]).astype(float)
    dst=np.concatenate([x['thermal_points'] for x in cal]).astype(float)
    cv2.setRNGSeed(42)
    H,inliers=cv2.findHomography(src,dst,cv2.RANSAC,3.,maxIters=5000,confidence=.995)
    if H is None or not np.isfinite(H).all() or abs(np.linalg.det(H))<1e-10:raise ValueError('Degenerate homography')
    for pair in {(x['rgb_video_id'],x['thermal_video_id']) for x in selected}:
        for role in ('calibration','validation'):
            if sum(x['role']==role and (x['rgb_video_id'],x['thermal_video_id'])==pair for x in selected)<2:
                raise ValueError('Each included video pair needs >=2 fit and >=2 held-out frames')
    errors=[]
    for x in val:
        e=np.linalg.norm(project(x['rgb_points'],H)-np.asarray(x['thermal_points']),axis=1)
        errors.append(dict(rgb=x['rgb'],median_px=float(np.median(e)),p95_px=float(np.percentile(e,95)),max_px=float(e.max())))
    passed=all(x['median_px']<=median_limit and x['p95_px']<=p95_limit for x in errors)
    rs,ts=next(iter(geometry))
    return dict(profile=profile,H_rgb_to_thermal=H.tolist(),rgb_size=list(rs),thermal_size=list(ts),
        fit_frames=len(cal),validation_frames=len(val),inlier_fraction=float(inliers.mean()),
        thresholds=dict(median_px=median_limit,p95_px=p95_limit),validation_errors=errors,
        point_validation_passed=passed,registration_verified=False,
        permitted_video_pairs=sorted({(x['rgb_video_id'],x['thermal_video_id']) for x in selected}),
        note='Passing control points is not global registration certification; inspect independent frames/near objects. No test-frame fitting.')

def map_boxes_strict(boxes,H,width,height,coverage):
    result=[]
    for b in boxes:
        x1,y1,x2,y2=map(float,b)
        corners=project([[x1,y1],[x2,y1],[x2,y2],[x1,y2]],H)
        nx1,ny1=corners.min(0);nx2,ny2=corners.max(0)
        if not(0<=nx1<nx2<=width and 0<=ny1<ny2<=height):
            raise ValueError('A labeled box leaves shared FoV. No silent clipping/dropping; define a separate evaluation protocol.')
        crop=coverage[int(np.floor(ny1)):int(np.ceil(ny2)),int(np.floor(nx1)):int(np.ceil(nx2))]
        if crop.size==0 or np.mean(crop>0)<.99:raise ValueError('Labeled object not fully supported by both views')
        result.append([float(nx1),float(ny1),float(nx2),float(ny2)])
    return result


def profile_for(assignments,pair,assignment_path):
    key='|'.join(pair)
    if key not in assignments:raise ValueError(f'No explicit calibration assignment for {key}')
    entry=assignments[key]
    rel=entry if isinstance(entry,str) else entry['profile']
    base=Path(assignment_path).resolve().parent
    profile=read(base/rel)
    if not profile['point_validation_passed']:raise ValueError('Calibration failed held-out point validation')
    if list(pair) not in profile['permitted_video_pairs']:
        # A different video may share a calibrated sensor rig, but size equality alone
        # is insufficient. Require explicit externally established rig provenance.
        if not isinstance(entry,dict) or entry.get('camera_geometry_verified') is not True:
            raise ValueError('Unvalidated video pair: need documented same-rig calibration provenance')
        proof=entry.get('rig_evidence')
        if not proof or not (base/proof).is_file():
            raise ValueError('Missing rig-evidence file for cross-video calibration transfer')
        profile=dict(profile,rig_evidence_sha256=hashlib.sha256((base/proof).read_bytes()).hexdigest())
    return profile

def apply(a):
    root=Path(a.root).resolve();dst=Path(a.output_root).resolve()
    if dst==root or root in dst.parents:raise ValueError('Use a separate output root outside the original dataset tree')
    if not a.visual_reviewed:raise ValueError('Inspect independent-frame overlays before using --visual-reviewed')
    assignments=read(a.assignments);raw=read(a.manifest);rows=rows_from(raw)
    out=[];seen=set()
    # Preflight all geometry, profile assignments and labels BEFORE emitting any transformed data.
    for i,row in enumerate(rows):
        rp,tp=local_path(root,row['rgb']),local_path(root,row['thermal'])
        pair=(video_id(rp.name),video_id(tp.name));key='|'.join(pair)
        profile=profile_for(assignments,pair,a.assignments)
        if not a.labeled and any(part in ('video_rgb_test','video_thermal_test','images_rgb_val','images_thermal_val') for part in rp.parts+tp.parts):
            raise ValueError('Held-out frames cannot be written as target training inputs')
        r,t=load_image(rp),load_image(tp);rs=[r.shape[1],r.shape[0]];ts=[t.shape[1],t.shape[0]]
        if rs!=profile['rgb_size'] or ts!=profile['thermal_size']:raise ValueError('Camera geometry differs from fitted profile')
        H=np.asarray(profile['H_rgb_to_thermal']);w,h=ts
        mask=cv2.warpPerspective(np.full(r.shape[:2],255,np.uint8),H,(w,h),flags=cv2.INTER_NEAREST)
        if float(np.mean(mask>0))<.8:raise ValueError('Less than 80% thermal canvas covered by warped RGB')
        if a.labeled:
            if raw.get('coordinate_system')!='native_rgb' or raw.get('classes')!=['person']:
                raise ValueError('Use repaired person-only native_rgb test labels')
            map_boxes_strict(row['boxes'],H,w,h,mask)
        identifier=str(row.get('id',i))
        if identifier in seen:raise ValueError('Duplicate sample ID')
        seen.add(identifier)
    if dst.exists():raise FileExistsError('Choose a NEW output root; existing registration output is preserved')
    dst.mkdir(parents=True)
    for i,row in enumerate(rows):
        rp,tp=local_path(root,row['rgb']),local_path(root,row['thermal'])
        key='|'.join((video_id(rp.name),video_id(tp.name)))
        profile=profile_for(assignments,(video_id(rp.name),video_id(tp.name)),a.assignments);H=np.asarray(profile['H_rgb_to_thermal'])
        r,t=load_image(rp),load_image(tp);h,w=t.shape[:2]
        mask=cv2.warpPerspective(np.full(r.shape[:2],255,np.uint8),H,(w,h),flags=cv2.INTER_NEAREST)
        # Unsupported RGB pixels cannot masquerade as available cross-modal evidence.
        # Shared field-of-view is represented explicitly by zeroing both streams there.
        rr=cv2.warpPerspective(r,H,(w,h));tt=t.copy();tt[mask==0]=0
        record=dict(id=str(row.get('id',i)),rgb=f'rgb/{i:07d}.png',thermal=f'thermal/{i:07d}.png',
                    coverage_mask=f'masks/{i:07d}.png',sequence_id=key,calibration_profile=profile['profile'])
        for rel,im in ((record['rgb'],rr),(record['thermal'],tt),(record['coverage_mask'],mask)):
            path=dst/rel;path.parent.mkdir(exist_ok=True)
            ok,buf=cv2.imencode('.png',im)
            if not ok:raise OSError('PNG encoding failed')
            buf.tofile(str(path))
        if a.labeled:
            record.update(boxes=map_boxes_strict(row['boxes'],H,w,h,mask),labels=row['labels'])
        out.append(record)
    save(dst/'manifest.json',dict(image_root=str(dst),coordinate_system='registered_rgb',classes=['person'],
        registration_model='validated approximate homography',registration_verified=False,
        note='Final review still required. Input profile geometry and camera pair enforced.',samples=out))
    print('Saved',dst/'manifest.json','; inspect overlays before enabling the training registration flag.')

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='cmd',required=True)
    s=sub.add_parser('select');s.add_argument('--root',default=ROOT);s.add_argument('--manifest',default=ROOT+r'\flir_train_manifest.json')
    s.add_argument('--index',type=int,default=0);s.add_argument('--profile',required=True)
    s.add_argument('--edit-pairs',help='Replace selected saved 1-based pair IDs, e.g. 6,7');s.add_argument('--role',choices=['calibration','validation'],required=True);s.add_argument('--output',default='registration/points.json');s.set_defaults(func=select)
    f=sub.add_parser('fit');f.add_argument('--points',default='registration/points.json');f.add_argument('--profile',required=True)
    f.add_argument('--output',default='registration/profile.json');f.add_argument('--median-limit',type=float,default=3.);f.add_argument('--p95-limit',type=float,default=8.)
    def fit(a):
        result=fit_records(read(a.points),a.profile,a.median_limit,a.p95_limit);save(a.output,result)
        print(json.dumps(result,indent=2))
        if not result['point_validation_passed']:raise SystemExit('Validation failed: do not apply this transform')
    f.set_defaults(func=fit)
    r=sub.add_parser('apply');r.add_argument('--root',default=ROOT);r.add_argument('--manifest',required=True)
    r.add_argument('--assignments',required=True);r.add_argument('--output-root',required=True)
    r.add_argument('--labeled',action='store_true');r.add_argument('--visual-reviewed',action='store_true');r.set_defaults(func=apply)
    a=p.parse_args();a.func(a)
if __name__=='__main__':main()
