"""Post-training diagnostic extraction for the LLVIP -> FLIR CausalFusion project.

Run from the project directory with its own Python environment. Uses only source
training annotations and unlabeled target-training teacher references. No training,
checkpoint changes, threshold tuning, or final target-test access. The measurements
are diagnostic, not independent benchmark results.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from data import Pairs
from interventions import intervene, FAMILIES
from model import Detector
from train import pseudo, resident, seed_all, to_device


def save_csv(path, rows):
    if not rows:
        print(f'No records for {path.name}; not writing a fabricated table.')
        return
    if any(isinstance(v, float) and not math.isfinite(v) for row in rows for v in row.values()):
        raise ValueError(f'Non-finite diagnostic values in {path.name}')
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def manifest_path(value):
    p = Path(value)
    if p.is_file():
        return str(p)
    candidate = Path('manifests') / p.name
    if candidate.is_file():
        return str(candidate.resolve())
    raise FileNotFoundError(value)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


@torch.no_grad()
def fixed_risks(ev, r, t, boxes, coalitions=False):
    cache = ev.encode(r, t)
    b = ev.original_boxes(boxes, r, cache)
    if coalitions:
        cls = {c: ev.fixed_risk(cache, b, c, full=False).cpu()
               for c in ((0, 0), (1, 0), (0, 1), (1, 1))}
        return cls, ev.fixed_risk(cache, b, (1, 1), full=True).cpu()
    return ev.fixed_risk(cache, b, (1, 1), full=True).cpu()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True, type=Path, help='Trusted local latest.pt from A0_full')
    p.add_argument('--source-images', type=int, default=16)
    p.add_argument('--target-images', type=int, default=16)
    p.add_argument('--objects-per-image', type=int, default=4)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    p.add_argument('--output', type=Path, default=Path('diagnostic_full_llvip_flir'))
    p.add_argument('--source-root')
    p.add_argument('--target-root')
    p.add_argument('--source-manifest')
    p.add_argument('--target-train-manifest')
    a = p.parse_args()
    if a.source_images < 0 or a.target_images < 0 or a.objects_per_image < 1:
        p.error('Invalid sampling limits')
    seed_all(a.seed)
    device = torch.device(a.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    # Checkpoints include a pickled ResponseBuffer. Load only checkpoints you created.
    state = torch.load(a.checkpoint, map_location='cpu', weights_only=False)
    cfg = dict(state['config'])
    verify_cfg = dict(cfg)
    cfg['pretrained'] = False  # avoid backbone downloads; checkpoint restores weights
    cfg['device'] = a.device
    if not cfg.get('enable_aux', True):
        raise ValueError('Use the full A0 checkpoint for reliability-head diagnostics')
    if cfg.get('variant') != 'A0_full':
        raise ValueError('Expected A0_full checkpoint')
    if cfg.get('protocol') != 'unregistered_native_resize_person_only':
        raise ValueError('Expected the LLVIP person-only native-resize protocol')
    if 'llvip' not in str(cfg['source_manifest']).lower():
        raise ValueError('Expected LLVIP source training manifest')
    cfg['source_root'] = a.source_root or cfg['source_root']
    cfg['target_root'] = a.target_root or cfg['target_root']
    cfg['source_manifest'] = manifest_path(a.source_manifest or cfg['source_manifest'])
    cfg['target_train_manifest'] = manifest_path(a.target_train_manifest or cfg['target_train_manifest'])
    for k in ('source_manifest', 'target_train_manifest'):
        expected = cfg.get('manifest_hashes', {}).get(k)
        if expected and sha256(cfg[k]) != expected:
            raise ValueError(f'{k} hash mismatch; use the training manifest from this checkpoint')
    mode = cfg.get('geometry_mode', 'registered')
    # Match the LLVIP trainer: source geometry uses Pairs' default.
    source = Pairs(cfg['source_root'], cfg['source_manifest'], True)
    target = Pairs(cfg['target_root'], cfg['target_train_manifest'], False, geometry_mode=mode)
    # Never use target test annotations for these training-domain diagnostics.
    student, ev, teacher = Detector(cfg), Detector(cfg, evaluator=True), Detector(cfg)
    for model, key in ((student, 'student'), (ev, 'evaluator'), (teacher, 'teacher')):
        model.load_state_dict(state[key], strict=True)
        model.eval()
    # Saved epoch uses zero-based indexing (see Runner.resume).
    n_epoch = int(state['epoch']) + 1
    if n_epoch < int(cfg['warmup_epochs']) + int(cfg['calibration_epochs']) + int(cfg['ramp_epochs']):
        raise ValueError('Use a checkpoint after gate ramp-up for this script')
    student.gate_mix = teacher.gate_mix = 1.0
    scales = state['scales']
    nodes = tuple(float(v) for v in cfg['nodes'])
    for scale in (scales['su'], scales['sv'], scales['si'], *scales['sk']):
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError('Invalid frozen measurement scale')
    a.output.mkdir(parents=True, exist_ok=False)
    utility, responses, joints, samples = [], [], [], []
    rng = np.random.default_rng(a.seed)
    roi_dir = a.output / 'roi_features'; roi_dir.mkdir(exist_ok=True)
    with torch.no_grad():
        for domain, dataset, count in (('source_train', source, a.source_images),
                                        ('target_train', target, a.target_images)):
            indices = rng.choice(len(dataset), min(count, len(dataset)), replace=False)
            for index in indices:
                r, t, y, key = to_device(dataset[int(index)], device)
                if domain == 'source_train':
                    boxes, labels = y['boxes'], y['labels']
                    if len(labels) and not bool((labels == 1).all()):
                        raise ValueError('Source labels must be binary foreground class 1')
                    confidence = torch.ones(len(boxes), device=device)
                else:
                    # Fixed two-view teacher-reference diagnostic from train.py;
                    # not a replay of train_variant.py's variant-specific filters.
                    with resident(teacher, device):
                        boxes, confidence, _, _ = pseudo(teacher, r, t, cfg)
                        labels = torch.ones(len(boxes), dtype=torch.long, device=device)
                original_count = len(boxes)
                samples.append(dict(domain=domain, image_index=int(index), image_key=str(key),
                                    available_references=original_count))
                if not original_count:
                    continue
                ids = rng.choice(original_count, min(a.objects_per_image, original_count), replace=False)
                ids = torch.as_tensor(ids, device=device, dtype=torch.long)
                boxes, labels, confidence = boxes[ids], labels[ids], confidence[ids]
                # Recover each modality's true regional feature tensor and mean activations.
                with resident(student, device):
                    cache = student.encode(r, t)
                    b = student.original_boxes(boxes, r, cache)
                    hr, ht = student.regions(cache, b)
                    h = torch.cat((hr.float().mean((2, 3)), ht.float().mean((2, 3))), dim=1)
                    uv, q, beta = student.heads(h)
                    gamma = q[:, 0] + q[:, 1] - q[:, 0] * q[:, 1]
                    pred_single = {(k, v): student.heads.single(h, k, v).cpu() for k in range(6) for v in nodes}
                    pred_joint = {(k, j, v, w): student.heads.joint(h, k, j, v, w).cpu()
                                  for k in range(3) for j in range(3, 6) for v in nodes for w in nodes}
                    np.savez_compressed(roi_dir / f'{domain}_{int(index)}.npz',
                        rgb_roi=hr.cpu().numpy(), thermal_roi=ht.cpu().numpy(),
                        boxes=boxes.cpu().numpy(), labels=labels.cpu().numpy(), q=q.cpu().numpy())
                    uv, q, beta, gamma = uv.cpu(), q.cpu(), beta.cpu(), gamma.cpu()
                    del cache, hr, ht, h, b
                with resident(ev, device):
                    cr, clean = fixed_risks(ev, r, t, boxes, coalitions=True)
                    phi_r = .5 * (cr[(0,0)] - cr[(1,0)] + cr[(0,1)] - cr[(1,1)])
                    phi_t = .5 * (cr[(0,0)] - cr[(0,1)] + cr[(1,0)] - cr[(1,1)])
                    phi = torch.stack((phi_r, phi_t), dim=1)
                    u = 1 - torch.exp(-phi.clamp_min(0) / scales['su'])
                    vstar = torch.exp(-clean / scales['sv'])
                    # Reuse the same sampled perturbations in every joint arm.
                    arms = {(k, v): intervene((r if k < 3 else t).clone(), k, v) for k in range(6) for v in nodes}
                    sing = {(k, v): fixed_risks(ev, arms[(k,v)] if k < 3 else r,
                                               t if k < 3 else arms[(k,v)], boxes)
                            for k in range(6) for v in nodes}
                    raw_joint = {(k,j,v,w): fixed_risks(ev, arms[(k,v)], arms[(j,w)], boxes)
                                 for k in range(3) for j in range(3,6) for v in nodes for w in nodes}
                    del arms
                measured_single = {c:(risk-clean)/scales['sk'][c[0]] for c, risk in sing.items()}
                measured_joint = {c:(risk-sing[(c[0],c[2])]-sing[(c[1],c[3])]+clean)/scales['si'] for c,risk in raw_joint.items()}
                burdens = torch.stack([torch.stack([val.clamp_min(0) for c,val in measured_single.items() if c[0] in fam]).mean(0) for fam in (range(3),range(3,6))],1)
                qstar = u*vstar[:,None]*torch.exp(-burdens/float(cfg['tau_q']))
                for i in range(len(boxes)):
                    base = dict(domain=domain,image_index=int(index),image_key=str(key),object_index=i,
                                class_id=int(labels[i]),reference_confidence=float(confidence[i]))
                    utility.append(dict(**base,phi_rgb=float(phi[i,0]),phi_thermal=float(phi[i,1]),
                        coalition_empty_risk=float(cr[(0,0)][i]),
                        coalition_rgb_risk=float(cr[(1,0)][i]),
                        coalition_thermal_risk=float(cr[(0,1)][i]),
                        coalition_both_risk=float(cr[(1,1)][i]),
                        measured_u_rgb=float(u[i,0]),measured_u_thermal=float(u[i,1]),measured_competence=float(vstar[i]),
                        predicted_u_rgb=float(uv[i,0]),predicted_u_thermal=float(uv[i,1]),predicted_competence=float(uv[i,2]),
                        measured_burden_rgb=float(burdens[i,0]),measured_burden_thermal=float(burdens[i,1]),
                        reference_q_rgb=float(qstar[i,0]),reference_q_thermal=float(qstar[i,1]),
                        predicted_q_rgb=float(q[i,0]),predicted_q_thermal=float(q[i,1]),beta=float(beta[i]),gamma=float(gamma[i]),clean_risk=float(clean[i])))
                    for (k,v), val in measured_single.items():
                        responses.append(dict(**base,family_id=k,family_name=FAMILIES[k],modality='RGB' if k<3 else 'thermal',severity=v,
                            clean_risk=float(clean[i]),intervened_risk=float(sing[(k,v)][i]),measured_response=float(val[i]),
                            predicted_response=float(pred_single[(k,v)][i])))
                    for (k,j,v,w), val in measured_joint.items():
                        joints.append(dict(**base,rgb_family=k,thermal_family=j,rgb_family_name=FAMILIES[k],thermal_family_name=FAMILIES[j],rgb_severity=v,thermal_severity=w,
                            clean_risk=float(clean[i]),rgb_only_risk=float(sing[(k,v)][i]),thermal_only_risk=float(sing[(j,w)][i]),
                            joint_risk=float(raw_joint[(k,j,v,w)][i]),measured_interaction=float(val[i]),predicted_interaction=float(pred_joint[(k,j,v,w)][i])))
                print(f'{domain}: image {index}, {len(boxes)} references processed', flush=True)
    save_csv(a.output/'object_reliability.csv',utility)
    save_csv(a.output/'single_intervention_responses.csv',responses)
    save_csv(a.output/'joint_intervention_responses.csv',joints)
    save_csv(a.output/'sample_coverage.csv',samples)
    meta=dict(checkpoint=str(a.checkpoint.resolve()),checkpoint_sha256=sha256(a.checkpoint),epoch=n_epoch,
              step=state['step'],variant=verify_cfg.get('variant'),gate_revision=verify_cfg.get('gate_revision'),
              gate_residual_strength=verify_cfg.get('gate_residual_strength'),registration_verified=verify_cfg.get('registration_verified'),
              protocol=verify_cfg.get('protocol'),seed=a.seed,nodes=nodes,scales=scales,
              transfer='LLVIP -> FLIR',classes=['person'],families=list(FAMILIES),
              source_objects=sum(x['domain']=='source_train' for x in utility),
              target_objects=sum(x['domain']=='target_train' for x in utility),
              objects=len(utility),single_records=len(responses),joint_records=len(joints),
              reference_policy={'source':'sampled source-training GT','target':'two-view EMA teacher refs from train.py on unlabeled target training; not target GT'},
              risk_definition='Binary evaluator negative log foreground probability; full risk adds lambda_box times (1-GIoU) for the person-class decoded box.',
              interpretation='Training-domain diagnostic, one intervention draw per image/family/severity; not proof of target accuracy or natural causal effects. ROI tensors are features, not spatial reliability probabilities.')
    (a.output/'diagnostic_metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    print(f'Saved {len(utility)} object records in {a.output.resolve()}')


if __name__ == '__main__':
    main()
