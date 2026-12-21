"""Explicit adapted A0-A6 definitions; multi-class native-resize protocol."""
from copy import deepcopy
VARIANTS={
 'A0_full':dict(label='Full configured model',agreement='both',enable_aux=True,lambda_adv=.01,lambda_response=.1,lambda_pseudo=1.),
 'A1_without_CSDA':dict(label='Without semantic and response domain alignment',agreement='both',enable_aux=True,lambda_adv=0.,lambda_response=0.,lambda_pseudo=1.),
 'A2_without_PL_loss':dict(label='Without target pseudo detection loss',agreement='both',enable_aux=True,lambda_adv=.01,lambda_response=.1,lambda_pseudo=0.),
 'A3_without_crossview':dict(label='Without weak-view agreement filtering',agreement='none',enable_aux=True,lambda_adv=.01,lambda_response=.1,lambda_pseudo=1.),
 'A4_RGB_agreement':dict(label='Flip plus RGB-path agreement',agreement='rgb',enable_aux=True,lambda_adv=.01,lambda_response=.1,lambda_pseudo=1.),
 'A5_thermal_agreement':dict(label='Flip plus thermal-path agreement',agreement='thermal',enable_aux=True,lambda_adv=.01,lambda_response=.1,lambda_pseudo=1.),
 'A6_without_aux':dict(label='Without calibration/response heads; neutral gates throughout',agreement='both',enable_aux=False,lambda_adv=.01,lambda_response=0.,lambda_pseudo=1.),
}
def variant_config(base,name,seed,output):
 if name not in VARIANTS:raise ValueError(name)
 c=deepcopy(base)
 if int(c.get('rpn_pre_nms_top_n_test',0)) != 3200 or int(c.get('rpn_post_nms_top_n_test',0)) != 800:
  raise ValueError('Final suite requires explicit RPN inference budget 3200/800')
 c.update(VARIANTS[name]);c.update(variant=name,seed=seed,output=str(output),experiment='A0_A6_residual_gate_v2',precision_revision='fp32_ROI_v1')
 c['candidate_policy']=dict(raw_class_threshold=.9,rpn_objectness_threshold=.7,joint_score_threshold=.7,weak_view_iou=.7,nms_iou=.5,max_candidates=100)
 return c
