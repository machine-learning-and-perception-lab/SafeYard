#!/usr/bin/env python3
"""
Valutazione finale di un checkpoint YOLOv8 sul TEST set di HangCon (classe singola).

Riporta Precision, Recall, F1, mAP@0.5, mAP@0.75, mAP@0.5:0.95 e velocità,
e salva tutto in <out>/test_metrics.json (+ curve PR/F1 e confusion matrix in <out>).

Uso:
  python evaluate.py --weights ../../models/hanging_loads.pt \
                     --data /data/HangCon_cls2/hangcon_cls2.yaml
"""
import argparse
import json
from pathlib import Path

from ultralytics import YOLO

EVAL_DIR = Path(__file__).resolve().parent / "runs" / "eval"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="test", choices=["test", "val"])
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--device", default="0")
    ap.add_argument("--conf", type=float, default=0.001, help="soglia bassa = protocollo standard per mAP")
    ap.add_argument("--iou", type=float, default=0.7, help="IoU della NMS")
    ap.add_argument("--project", default=str(EVAL_DIR))
    ap.add_argument("--name", default=None)
    ap.add_argument("--save-json", action="store_true", help="salva anche predictions.json in formato COCO")
    args = ap.parse_args()

    weights = Path(args.weights)
    # runs/<run>/weights/best.pt -> <run>; models/hanging_loads.pt -> hanging_loads
    run_name = weights.parents[1].name if weights.parent.name == "weights" else weights.stem
    name = args.name or f"{run_name}_{args.split}"
    model = YOLO(args.weights)
    m = model.val(
        data=args.data,
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        conf=args.conf,
        iou=args.iou,
        single_cls=True,
        plots=True,
        save_json=args.save_json,
        project=args.project,
        name=name,
        exist_ok=True,
    )

    p, r = float(m.box.mp), float(m.box.mr)
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    res = {
        "weights": str(Path(args.weights).resolve()),
        "split": args.split,
        "imgsz": args.imgsz,
        "conf": args.conf,
        "nms_iou": args.iou,
        "precision": p,
        "recall": r,
        "f1": f1,
        "mAP50": float(m.box.map50),
        "mAP75": float(m.box.map75),
        "mAP50_95": float(m.box.map),
        "speed_ms_per_img": {k: float(v) for k, v in m.speed.items()},
    }
    out = Path(m.save_dir) / f"{args.split}_metrics.json"
    out.write_text(json.dumps(res, indent=2))

    print(f"\n=== {args.split.upper()} — {args.weights} ===")
    for k in ("precision", "recall", "f1", "mAP50", "mAP75", "mAP50_95"):
        print(f"{k:>10}: {res[k]:.4f}")
    print(f"     speed: {res['speed_ms_per_img']}")
    print(f"Salvato in {out}")


if __name__ == "__main__":
    main()