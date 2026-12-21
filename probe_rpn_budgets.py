"""Read-only RPN proposal-budget probe on labeled M3FD source images.

This script does NOT train, alter weights, tune on FLIR labels, or save checkpoints.
It compares proposal recall for several inference-time RPN pre/post-NMS budgets.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torchvision.ops import box_iou

from data import Pairs
from model import Detector


BUDGETS = [
    (400, 100),
    (800, 200),
    (1200, 300),
    (2000, 500),
]


def _recall_for_boxes(gt, proposals, labels, class_names):
    if len(gt) == 0:
        return {"objects": 0, "recall50": None, "recall75": None,
                "per_class": {}, "size_bins": {}}
    if len(proposals):
        best = box_iou(gt, proposals).max(dim=1).values
    else:
        best = gt.new_zeros((len(gt),))

    out = {
        "objects": int(len(gt)),
        "proposals": int(len(proposals)),
        "recall50": float((best >= 0.50).float().mean()),
        "recall75": float((best >= 0.75).float().mean()),
        "per_class": {},
        "size_bins": {},
    }

    for class_id, class_name in enumerate(class_names, start=1):
        mask = labels == class_id
        if mask.any():
            vals = best[mask]
            out["per_class"][class_name] = {
                "objects": int(mask.sum()),
                "recall50": float((vals >= 0.50).float().mean()),
                "recall75": float((vals >= 0.75).float().mean()),
            }

    wh = (gt[:, 2:] - gt[:, :2]).clamp(min=0)
    area = wh[:, 0] * wh[:, 1]
    bins = {
        "small_lt_32px": area < (32 ** 2),
        "medium_32_to_96px": (area >= (32 ** 2)) & (area < (96 ** 2)),
        "large_ge_96px": area >= (96 ** 2),
    }
    for name, mask in bins.items():
        if mask.any():
            vals = best[mask]
            out["size_bins"][name] = {
                "objects": int(mask.sum()),
                "recall50": float((vals >= 0.50).float().mean()),
                "recall75": float((vals >= 0.75).float().mean()),
            }
    return out


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--count", type=int, default=128)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--output", default="")
    args = ap.parse_args()

    if args.count < 1:
        raise SystemExit("--count must be >= 1")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = dict(ckpt["config"])
    cfg["pretrained"] = False
    device = torch.device(args.device)

    model = Detector(cfg).to(device)
    model.load_state_dict(ckpt["student"])
    model.eval()
    model.gate_mix = 1.0

    ds = Pairs(
        cfg["source_root"], cfg["source_manifest"], True,
        geometry_mode=cfg.get("geometry_mode", "registered")
    )
    n = min(args.count, len(ds))
    indices = np.linspace(0, len(ds) - 1, n, dtype=int)

    # Keep the checkpoint-defined settings and restore them after each probe.
    old_pre = dict(model.rpn._pre_nms_top_n)
    old_post = dict(model.rpn._post_nms_top_n)

    accum = {
        f"pre{pre}_post{post}": {
            "objects": 0, "hits50": 0, "hits75": 0, "proposals_total": 0,
            "classes": {}, "sizes": {}
        }
        for pre, post in BUDGETS
    }

    for index in indices:
        rgb, thermal, target, sample_id = ds[int(index)]
        rgb, thermal = rgb.to(device), thermal.to(device)
        cache = model.encode(rgb, thermal, target)
        images, _, _, neutral_features, transformed_targets = cache
        gt = transformed_targets[0]["boxes"]
        labels = transformed_targets[0]["labels"]

        for pre, post in BUDGETS:
            model.rpn._pre_nms_top_n["testing"] = pre
            model.rpn._post_nms_top_n["testing"] = post
            proposals, _ = model.rpn(images, neutral_features, None)
            # RPN proposals may be returned on CPU while transformed GT boxes
            # remain on CUDA. Move proposals to the GT device for IoU calculation.
            prop = proposals[0].to(device=gt.device, dtype=gt.dtype)
            one = _recall_for_boxes(gt, prop, labels, ds.classes)
            key = f"pre{pre}_post{post}"
            a = accum[key]
            a["objects"] += one["objects"]
            a["proposals_total"] += one["proposals"]
            if one["objects"]:
                a["hits50"] += round(one["recall50"] * one["objects"])
                a["hits75"] += round(one["recall75"] * one["objects"])
            for cname, stats in one["per_class"].items():
                c = a["classes"].setdefault(cname, {"objects": 0, "hits50": 0, "hits75": 0})
                c["objects"] += stats["objects"]
                c["hits50"] += round(stats["recall50"] * stats["objects"])
                c["hits75"] += round(stats["recall75"] * stats["objects"])
            for sname, stats in one["size_bins"].items():
                s = a["sizes"].setdefault(sname, {"objects": 0, "hits50": 0, "hits75": 0})
                s["objects"] += stats["objects"]
                s["hits50"] += round(stats["recall50"] * stats["objects"])
                s["hits75"] += round(stats["recall75"] * stats["objects"])

    model.rpn._pre_nms_top_n.update(old_pre)
    model.rpn._post_nms_top_n.update(old_post)

    report = {
        "checkpoint": str(Path(args.checkpoint)),
        "completed_epoch": int(ckpt["epoch"]) + 1,
        "images": int(n),
        "scope": "Labeled M3FD source only; no FLIR target labels or test annotations used.",
        "method": "Same trained RPN weights; inference-time pre/post-NMS proposal budgets varied only.",
        "class_order": ds.classes,
        "results": {}
    }
    for key, a in accum.items():
        o = a["objects"]
        report["results"][key] = {
            "objects": o,
            "mean_proposals_per_image": a["proposals_total"] / max(n, 1),
            "recall50": a["hits50"] / max(o, 1),
            "recall75": a["hits75"] / max(o, 1),
            "per_class": {
                k: {"objects": v["objects"],
                    "recall50": v["hits50"] / max(v["objects"], 1),
                    "recall75": v["hits75"] / max(v["objects"], 1)}
                for k, v in a["classes"].items()
            },
            "size_bins": {
                k: {"objects": v["objects"],
                    "recall50": v["hits50"] / max(v["objects"], 1),
                    "recall75": v["hits75"] / max(v["objects"], 1)}
                for k, v in a["sizes"].items()
            }
        }

    out = Path(args.output) if args.output else Path(args.checkpoint).parent / "rpn_budget_probe.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
