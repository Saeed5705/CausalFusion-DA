"""Recompute the A0 pilot engineering gate with a specified inference RPN budget.

This script does not train, change checkpoint weights, use FLIR test labels, or
alter optimizer state. It updates only source_fit_epoch_<pilot_epoch>.json and
gatefix_pilot_report.json after evaluating labeled M3FD source-training images.
"""
import argparse
import json
from pathlib import Path
import torch

from data import Pairs
from model import Detector
from diagnose_detection import inspect
from gatefix_checks import assess


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--count", type=int, default=128)
    p.add_argument("--device", default="cuda")
    p.add_argument("--rpn-pre-nms", type=int, default=3200)
    p.add_argument("--rpn-post-nms", type=int, default=800)
    a = p.parse_args()

    if a.count < 1:
        raise SystemExit("--count must be >= 1")
    if a.rpn_pre_nms < a.rpn_post_nms or a.rpn_post_nms < 1:
        raise SystemExit("Require rpn-pre-nms >= rpn-post-nms >= 1")
    if a.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")

    ckpt_path = Path(a.checkpoint).resolve()
    out = ckpt_path.parent
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = dict(ck["config"])
    cfg["pretrained"] = False
    cfg["rpn_pre_nms_top_n_test"] = a.rpn_pre_nms
    cfg["rpn_post_nms_top_n_test"] = a.rpn_post_nms

    model = Detector(cfg).to(a.device)
    model.load_state_dict(ck["student"])
    model.eval()
    model.gate_mix = 1.0
    model.rpn._pre_nms_top_n["testing"] = a.rpn_pre_nms
    model.rpn._post_nms_top_n["testing"] = a.rpn_post_nms

    source = Pairs(
        cfg["source_root"],
        cfg["source_manifest"],
        True,
        geometry_mode=cfg.get("geometry_mode", "registered"),
    )
    result = inspect(model, source, a.device, a.count, True)
    result["rpn_inference_budget"] = {
        "pre_nms": a.rpn_pre_nms,
        "post_nms": a.rpn_post_nms,
        "images": min(a.count, len(source)),
        "scope": "Labeled M3FD source-training images only",
    }
    result["checkpoint"] = str(ckpt_path)
    result["completed_epoch"] = int(ck["epoch"]) + 1

    epoch = int(cfg["pilot_epoch"])
    source_path = out / f"source_fit_epoch_{epoch:03d}.json"
    if source_path.exists():
        backup_source = out / f"source_fit_epoch_{epoch:03d}_before_rpn800.json"
        if not backup_source.exists():
            backup_source.write_bytes(source_path.read_bytes())
    source_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    # gatefix_checks uses the existing two-epoch activity log and the newly
    # measured source-fit JSON. It retains all predeclared thresholds.
    report = assess(out, cfg)
    report["rpn_inference_budget"] = result["rpn_inference_budget"]
    report["source_checkpoint"] = str(ckpt_path)
    report["source_images_evaluated"] = result["images"]
    report["source_fit_path"] = str(source_path)
    gate_path = out / "gatefix_pilot_report.json"
    if gate_path.exists():
        backup_gate = out / "gatefix_pilot_report_before_rpn800.json"
        if not backup_gate.exists():
            backup_gate.write_bytes(gate_path.read_bytes())
    gate_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2))
    print(f"\nUpdated source diagnostic: {source_path}")
    print(f"Updated pilot gate report: {gate_path}")
    if report["passed"]:
        print("\nPILOT GATE PASSED. This is an engineering gate, not target benchmark accuracy.")
    else:
        print("\nPILOT GATE STILL BLOCKED. Do not launch the full A0-A6 suite.")


if __name__ == "__main__":
    main()
