"""Predeclared engineering checks, NOT target validation or precision estimates."""
import json
from contracts import config_hash

def assess(out,cfg):
 epoch=cfg['pilot_epoch']
 source=json.loads((out/f'source_fit_epoch_{epoch:03d}.json').read_text())
 history={x['epoch']:x for x in [json.loads(l) for l in (out/'epoch_summaries.jsonl').read_text().splitlines() if l.strip()]}
 recent=[history[e] for e in range(epoch-1,epoch+1) if e in history]
 checks=dict(source_proposals=source['proposal_recall50']>=cfg['pilot_source_proposal_min'],
             source_detection=source['detection_recall50_at_score_floor_0001']>=cfg['pilot_source_recall_min'],
             source_gt_roi_localization=source['diagnostics']['gt_box_giou']['mean']>=cfg['pilot_source_gt_giou_min'],
             target_pseudo_loss_active=len(recent)==2 and all(x['pseudo_loss_steps']>0 for x in recent),
             target_calibration_active=len(recent)==2 and all(x['target_calibrations']>0 for x in recent))
 return dict(passed=all(checks.values()),checks=checks,config_hash=config_hash(cfg),completed_prefix_epoch=epoch,
   source_training_fit=source,last_two_epoch_activity=recent,target_test_annotations_used=False,
   note='Source fit and nonzero target activity are engineering prerequisites only, not proof of target correctness or accuracy. Thresholds are fixed, not selected on test performance.')
