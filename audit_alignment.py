"""Training-only automatic alignment candidate audit. Never certifies registration."""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import re
import cv2
import numpy as np
from PIL import Image

CANVAS=(640,512)

def identity(path):
 m=re.search(r'video-(.+?)-frame-(\d+)',str(path))
 return (m.group(1),int(m.group(2))) if m else (None,None)

def frame_groups(rows):
 groups=defaultdict(list)
 for i,row in enumerate(rows):
  rv,rf=identity(row['rgb']);tv,tf=identity(row['thermal'])
  groups[(rv or str(Path(row['rgb']).parent),tv or str(Path(row['thermal']).parent))].append((i,row))
 for key in groups:groups[key].sort(key=lambda z:(identity(z[1]['rgb'])[1] or 0,z[1]['id']))
 return groups

def load(path):
 with Image.open(path) as im:
  image=np.asarray(im.convert('RGB'));size=im.size
 return cv2.cvtColor(image,cv2.COLOR_RGB2BGR),size

def representation(bgr):
 g=cv2.cvtColor(cv2.resize(bgr,CANVAS),cv2.COLOR_BGR2GRAY)
 g=cv2.createCLAHE(clipLimit=2.,tileGridSize=(8,8)).apply(g)
 dx=cv2.Sobel(g,cv2.CV_32F,1,0,ksize=3);dy=cv2.Sobel(g,cv2.CV_32F,0,1,ksize=3)
 mag=cv2.magnitude(dx,dy);hi=float(np.percentile(mag,99))
 return np.uint8(np.clip(mag/max(hi,1.)*255,0,255))

def correspondences(rgb,thermal):
 sift=cv2.SIFT_create(nfeatures=2500)
 kr,dr=sift.detectAndCompute(representation(rgb),None)
 kt,dt=sift.detectAndCompute(representation(thermal),None)
 empty=np.zeros((0,2),np.float32)
 if dr is None or dt is None or min(len(dr),len(dt))<2:return empty,empty
 matcher=cv2.BFMatcher(cv2.NORM_L2)
 def ratios(a,b):
  pairs=matcher.knnMatch(a,b,k=2)
  return {m.queryIdx:m.trainIdx for pair in pairs if len(pair)==2 for m,n in [pair] if m.distance<.75*n.distance}
 forward=ratios(dt,dr);reverse=ratios(dr,dt)
 pairs=[(t,r) for t,r in forward.items() if reverse.get(r)==t]
 return np.asarray([kt[t].pt for t,r in pairs],np.float32).reshape(-1,2),np.asarray([kr[r].pt for t,r in pairs],np.float32).reshape(-1,2)

def project(points,matrix):
 return cv2.perspectiveTransform(np.asarray(points,np.float32).reshape(1,-1,2),np.asarray(matrix,np.float64))[0]

def coverage(points):
 return float(cv2.contourArea(cv2.convexHull(np.asarray(points,np.float32))))/(CANVAS[0]*CANVAS[1]) if len(points)>=3 else 0.

def plausible(matrix):
 if matrix is None or not np.isfinite(matrix).all():return False
 a=matrix[:2,:2];singular=np.linalg.svd(a,compute_uv=False)
 if np.linalg.det(a)<=0 or min(singular)<.35 or max(singular)>3 or max(singular)/min(singular)>3:return False
 corners=np.float32([[0,0],[640,0],[640,512],[0,512]])
 warped=project(corners,matrix)
 intersection,_=cv2.intersectConvexConvex(corners,warped.astype(np.float32))
 return float(intersection)/(640*512)>=.3

def fit(pairs):
 valid=[(a,b) for a,b in pairs if len(a)>=6]
 if len(valid)<2:return None,dict(reason='Fewer than two fitting frames with six reciprocal matches')
 a=np.concatenate([p[0] for p in valid]);b=np.concatenate([p[1] for p in valid])
 cv2.setRNGSeed(42)
 affine,mask=cv2.estimateAffine2D(a,b,method=cv2.RANSAC,ransacReprojThreshold=3.,maxIters=5000,confidence=.995,refineIters=10)
 if affine is None:return None,dict(reason='RANSAC could not estimate an affine candidate')
 matrix=np.vstack((affine,[0.,0.,1.]));mask=mask.ravel().astype(bool)
 report=dict(matches=len(a),inliers=int(mask.sum()),inlier_fraction=float(mask.mean()),thermal_coverage=coverage(a[mask]),rgb_coverage=coverage(b[mask]),plausible=plausible(matrix))
 enough=int(mask.sum())>=20 and mask.mean()>=.35 and min(report['thermal_coverage'],report['rgb_coverage'])>=.08
 if not report['plausible'] or not enough:return None,dict(reason='Insufficient spread/support or implausible affine',**report)
 return matrix,report

def verify(a,b,matrix):
 if len(a)<12:return dict(passed=False,matches=len(a),reason='Insufficient independent-frame matches')
 error=np.linalg.norm(project(a,matrix)-b,axis=1);base=np.linalg.norm(a-b,axis=1);good=error<=4.
 supported=bool(good.mean()>=.5 and int(good.sum())>=12 and min(coverage(a[good]),coverage(b[good]))>=.08)
 median=float(np.median(error));baseline=float(np.median(base))
 # Coherent out-of-fit-frame matches must improve resize, unless already close.
 improved=median<=3. and (baseline<=3. or median<=.8*baseline)
 return dict(passed=bool(supported and improved),matches=len(a),inliers=int(good.sum()),inlier_fraction=float(good.mean()),median_error_work_px=median,
  baseline_resize_median_error_work_px=baseline,thermal_coverage=coverage(a[good]),rgb_coverage=coverage(b[good]))

def native_matrix(matrix,rgb_size,thermal_size):
 return np.diag([rgb_size[0]/640,rgb_size[1]/512,1.])@matrix@np.diag([640/thermal_size[0],512/thermal_size[1],1.])

def overlay(rgb,thermal,matrix,path,title):
 r=cv2.resize(rgb,CANVAS);t=cv2.resize(thermal,CANVAS)
 warped=cv2.warpPerspective(t,matrix,CANVAS)
 valid=cv2.warpPerspective(np.ones((512,640),np.uint8),matrix,CANVAS)>0
 def panel(image,mask):
  # RGB grayscale plus thermal edges; edges are not ground truth correspondences.
  g=cv2.cvtColor(r,cv2.COLOR_BGR2GRAY);out=cv2.cvtColor(g,cv2.COLOR_GRAY2BGR)
  edges=cv2.Canny(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY),50,120)>0
  out[edges&mask]=(0,255,0);return out
 before=panel(t,np.ones((512,640),bool));after=panel(warped,valid)
 merged=np.hstack((before,after));merged=cv2.copyMakeBorder(merged,52,0,0,0,cv2.BORDER_CONSTANT,value=(20,20,20))
 cv2.putText(merged,'BEFORE: resize only                 AFTER: unverified affine candidate',(12,20),cv2.FONT_HERSHEY_SIMPLEX,.6,(255,255,255),1)
 cv2.putText(merged,title[:140],(12,43),cv2.FONT_HERSHEY_SIMPLEX,.42,(255,255,255),1)
 if not cv2.imwrite(str(path),merged):raise OSError(f'Cannot write overlay {path}')

def audit(manifest,root,out,max_groups=8,per_group=8):
 raw=json.loads(Path(manifest).read_text());rows=raw['samples'];out=Path(out)
 if raw.get('coordinate_system')!='native_rgb':raise ValueError('Expected the native-RGB training manifest')
 if any('test' in Path(row[k].replace('\\','/')).parts[0].lower() or 'val' in Path(row[k].replace('\\','/')).parts[0].lower() for row in rows for k in ('rgb','thermal')):
  raise ValueError('This tool is restricted to training image paths, not validation/test images')
 if out.exists() and any(out.iterdir()):raise ValueError('Output folder is not empty; choose a new --output to preserve earlier evidence')
 out.mkdir(parents=True,exist_ok=True);(out/'overlays').mkdir()
 root=Path(raw.get('image_root') or root);groups=frame_groups(rows)
 counts=dict(pairs=len(rows),video_pair_groups=len(groups),duplicate_ids=len(rows)-len({r['id'] for r in rows}),duplicate_rgb_paths=len(rows)-len({r['rgb'] for r in rows}),duplicate_thermal_paths=len(rows)-len({r['thermal'] for r in rows}))
 missing=[];mismatches=[]
 for row in rows:
  for k in ('rgb','thermal'):
   if not (root/row[k]).is_file():missing.append(dict(id=row['id'],modality=k,path=str(root/row[k])))
  rf,tf=identity(row['rgb'])[1],identity(row['thermal'])[1]
  if rf is None or tf is None or rf!=tf:mismatches.append(row['id'])
 counts.update(missing_paths=len(missing),frame_number_mismatches=len(mismatches))
 report=dict(manifest_sha256=hashlib.sha256(Path(manifest).read_bytes()).hexdigest(),root=str(root),counts=counts,missing_paths=missing,frame_mismatch_ids=mismatches,
  registration_verified=False,target_annotations_used=False,training_only=True,working_canvas=list(CANVAS),groups=[],note='Automatic consistency is not verified camera calibration, same-scene proof or person-level registration. No aligned training manifest is produced.')
 selected=sorted(groups)
 if max_groups and len(selected)>max_groups:selected=[selected[i] for i in np.linspace(0,len(selected)-1,max_groups,dtype=int)]
 for number,key in enumerate(selected):
  group=groups[key];gid=hashlib.sha256('|'.join(key).encode()).hexdigest()[:12]
  indices=np.linspace(0,len(group)-1,min(per_group,len(group)),dtype=int)
  record=dict(group=gid,rgb_video=key[0],thermal_video=key[1],total_pairs=len(group),registration_verified=False,samples=[],status='failed')
  loaded=[]
  for pos in indices:
   index,row=group[int(pos)]
   sample=dict(manifest_index=index,id=row['id'],rgb=row['rgb'],thermal=row['thermal'],role='fit' if len(record['samples'])%2==0 else 'check')
   record['samples'].append(sample)
   try:
    rf,tf=identity(row['rgb'])[1],identity(row['thermal'])[1]
    if rf is None or tf is None or rf!=tf:raise ValueError('Frame numbers differ or cannot be parsed; not a fitting/check pair')
    rgb,rs=load(root/row['rgb']);thermal,ts=load(root/row['thermal'])
    sample.update(rgb_size=list(rs),thermal_size=list(ts))
    a,b=correspondences(rgb,thermal);sample['reciprocal_matches']=len(a)
    loaded.append((sample,a,b,rs,ts))
   except (OSError,ValueError,cv2.error) as e:sample['error']=str(e)
  dims={(tuple(z[3]),tuple(z[4])) for z in loaded}
  fit_pairs=[(a,b) for sample,a,b,rs,ts in loaded if sample['role']=='fit']
  matrix,fit_report=fit(fit_pairs) if len(dims)==1 else (None,dict(reason='Sampled dimensions vary, or no images readable; do not assume one affine'))
  record['fit']=fit_report
  if matrix is not None:
   record['candidate_work_matrix']=matrix.tolist();record['candidate_thermal_to_rgb_native']=native_matrix(matrix,*next(iter(dims))).tolist()
   checks=[]
   for sample,a,b,rs,ts in loaded:
    if sample['role']!='check':continue
    result=verify(a,b,matrix);sample['verification']=result;checks.append(result['passed'])
    rgb,_=load(root/sample['rgb']);thermal,_=load(root/sample['thermal'])
    name=f'{gid}_{sample["manifest_index"]:06d}.png';overlay(rgb,thermal,matrix,out/'overlays'/name,sample['id']+' | held-out TRAIN frame | '+('consistent' if result['passed'] else 'FAILED'))
    sample['overlay']='overlays/'+name
   record['status']='candidate_consistent_needs_visual_review' if len(checks)>=2 and all(checks) else 'failed_independent_frame_check'
  else:
   # Still expose raw mismatch when cross-modal feature matching fails.
   for sample,a,b,rs,ts in loaded:
    if sample['role']=='check':
     rgb,_=load(root/sample['rgb']);thermal,_=load(root/sample['thermal']);name=f'{gid}_{sample["manifest_index"]:06d}_no_fit.png'
     overlay(rgb,thermal,np.eye(3),out/'overlays'/name,sample['id']+' | NO ACCEPTED FIT; both panels resize-only');sample['overlay']='overlays/'+name
     break
  report['groups'].append(record)
  (out/'alignment_audit_report.json').write_text(json.dumps(report,indent=2))
  print(f'{number+1}/{len(selected)} {gid}: {record["status"]}',flush=True)
 report['status_counts']=dict(Counter(g['status'] for g in report['groups']))
 (out/'alignment_audit_report.json').write_text(json.dumps(report,indent=2))
 print(json.dumps(dict(**counts,audited_groups=len(selected),status_counts=report['status_counts'],registration_verified=False),indent=2));return report

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--manifest',default=r'E:\saeedwork\implimentation\LLVIP_to_FLIR_CausalFusion_Revised\LLVIP_to_FLIR\manifests\flir_train_unlabeled.json')
 p.add_argument('--root',default=r'E:\saeedwork\FLIR_dataset\FLIR_ADAS_v2');p.add_argument('--output',default='alignment_audit_train');p.add_argument('--max-groups',type=int,default=8,help='0 audits all groups');p.add_argument('--per-group',type=int,default=8)
 a=p.parse_args()
 if a.max_groups<0 or a.per_group<6:p.error('Use max-groups >=0 and per-group >=6')
 audit(a.manifest,a.root,a.output,a.max_groups,a.per_group)
