#!/usr/bin/env python3
"""
Training (fine-tuning da pesi pre-addestrati) di YOLOv8 / YOLO-World su HangCon,
singola classe "Hanging object with rope" (exp3, id 2 -> rimappato a 0 da prepare_dataset.py).

Ad ogni epoca Ultralytics valuta sul val set e salva:
  runs/<name>/weights/last.pt  -> ultima epoca
  runs/<name>/weights/best.pt  -> epoca con fitness migliore sul val
Fitness di default Ultralytics = 0.1 * mAP@0.5 + 0.9 * mAP@0.5:0.95 (cioè di fatto mAP50-95).
Le metriche per epoca finiscono in runs/<name>/results.csv.
Il best.pt da usare nell'applicativo va copiato in models/hanging_loads.pt (vedi README).

Uso:
  python train.py --data /data/HangCon_cls2/hangcon_cls2.yaml --model yolov8m-worldv2.pt --epochs 100 --batch 8
  # riprendere un training interrotto:
  python train.py --resume runs/yolov8m-worldv2_cls2/weights/last.pt
"""
import argparse
from pathlib import Path

from ultralytics import YOLO

RUNS_DIR = Path(__file__).resolve().parent / "runs"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="yaml generato da prepare_dataset.py")
    ap.add_argument("--model", default="yolov8m.pt",
                    help="pesi di partenza (yolov8n/s/m/l/x.pt = fine-tuning da COCO; yolov8m.yaml = da zero)")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640, help="le immagini HangCon sono 640x360")
    ap.add_argument("--batch", type=int, default=16, help="-1 = auto-batch in base alla VRAM")
    ap.add_argument("--device", default="0", help="'0', '0,1', 'cpu'")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--optimizer", default="auto", help="auto | SGD | AdamW ...")
    ap.add_argument("--lr0", type=float, default=None, help="None = default Ultralytics")
    ap.add_argument("--patience", type=int, default=30, help="early stopping (epoche senza miglioramento sul val)")
    ap.add_argument("--project", default=str(RUNS_DIR))
    ap.add_argument("--name", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cache", default=False, help="False | ram | disk")
    ap.add_argument("--resume", default=None, help="path a last.pt per riprendere")
    args = ap.parse_args()

    if args.resume:
        YOLO(args.resume).train(resume=True)
        return

    if not args.data:
        ap.error("--data è obbligatorio (tranne con --resume)")

    name = args.name or f"{args.model.split('/')[-1].split('.')[0]}_cls2"
    extra = {}
    if args.lr0 is not None:
        extra["lr0"] = args.lr0

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        optimizer=args.optimizer,
        patience=args.patience,
        project=args.project,
        name=name,
        seed=args.seed,
        deterministic=True,
        cache=args.cache,
        single_cls=True,   # una sola classe (già rimappata a 0)
        val=True,          # valutazione sul val ad ogni epoca -> best.pt
        save=True,
        plots=True,
        exist_ok=False,
        **extra,
    )

    # Valutazione finale del best.pt sul val (riepilogo)
    best = YOLO(f"{model.trainer.save_dir}/weights/best.pt")
    m = best.val(data=args.data, split="val", imgsz=args.imgsz, batch=args.batch if args.batch > 0 else 16,
                 device=args.device, plots=False)
    print("\n=== best.pt sul VAL ===")
    print(f"P={m.box.mp:.4f}  R={m.box.mr:.4f}  mAP50={m.box.map50:.4f}  mAP50-95={m.box.map:.4f}")
    print(f"Checkpoint migliore: {model.trainer.save_dir}/weights/best.pt")


if __name__ == "__main__":
    main()