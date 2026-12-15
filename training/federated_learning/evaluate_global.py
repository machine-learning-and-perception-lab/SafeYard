"""Valuta un modello globale federato sul test set held-out (CHVG, mai visto
da nessun client durante l'addestramento) e, con --compare-backend, anche il
modello PPE centralizzato usato dall'applicativo (models/ppe.pt), sullo
stesso test set e con gli stessi parametri.

Uso:
    python evaluate_global.py --run fedavg --compare-backend   # best_global.pt
    python evaluate_global.py --run fedavg --round 20          # un round preciso
    python evaluate_global.py --checkpoint runs/fedavg/global_model/global_round_20.pt

Risultati: runs/<run>/test_<checkpoint>.json (solo con --run) e grafici di
validazione Ultralytics in runs/eval/<checkpoint>/.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from fl_config import FL_ROOT
from fl_model import load_model

# Modello PPE centralizzato usato dall'applicativo (models/ nella radice del repository).
BACKEND_MODEL = FL_ROOT.parents[1] / "models" / "ppe.pt"
TEST_YAML = FL_ROOT / "federated_data" / "test.yaml"


def evaluate(checkpoint: Path, args: argparse.Namespace) -> dict:
    print(f"\nModello valutato: {checkpoint}")
    model = load_model(checkpoint)
    metrics = model.val(
        data=str(args.test_yaml), split="val", imgsz=args.imgsz, batch=args.batch,
        device=args.device, plots=False, verbose=True,
        project=str(FL_ROOT / "runs" / "eval"), name=checkpoint.stem, exist_ok=True,
    )
    per_class = {name: float(metrics.box.maps[index]) for index, name in metrics.names.items()}
    return {
        "checkpoint": str(checkpoint),
        "mAP50": float(metrics.box.map50),
        "mAP50-95": float(metrics.box.map),
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "per_class_mAP50-95": per_class,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", default="fedavg", help="nome del run in runs/")
    parser.add_argument("--round", type=int, default=None, help="round da valutare (default: best_global.pt)")
    parser.add_argument("--checkpoint", type=Path, default=None, help="checkpoint esplicito (ignora --run/--round)")
    parser.add_argument("--compare-backend", action="store_true", help="valuta anche il modello PPE dell'applicativo (models/ppe.pt)")
    parser.add_argument("--test-yaml", type=Path, default=TEST_YAML)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    if args.checkpoint is not None:
        checkpoint, output = args.checkpoint, None
    else:
        model_dir = FL_ROOT / "runs" / args.run / "global_model"
        name = f"global_round_{args.round}.pt" if args.round is not None else "best_global.pt"
        checkpoint, output = model_dir / name, FL_ROOT / "runs" / args.run / f"test_{Path(name).stem}.json"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint non trovato: {checkpoint}. Esegui prima run_simulation.py")

    results = {"modello" if args.checkpoint else "federated": evaluate(checkpoint, args)}
    if args.compare_backend:
        results["backend"] = evaluate(BACKEND_MODEL, args)

    print("\n" + "=" * 60)
    print(f"RISULTATI SUL TEST SET HELD-OUT ({args.test_yaml})")
    print("=" * 60)
    columns = list(results)
    print(f"{'metrica':<22}" + "".join(f"{column:>14}" for column in columns))
    for key in ("mAP50", "mAP50-95", "precision", "recall"):
        print(f"{key:<22}" + "".join(f"{results[column][key]:>14.4f}" for column in columns))
    for class_name in results[columns[0]]["per_class_mAP50-95"]:
        label = f"{class_name} (mAP50-95)"
        print(f"{label:<22}" + "".join(f"{results[c]['per_class_mAP50-95'].get(class_name, float('nan')):>14.4f}" for c in columns))

    if output is not None:
        output.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nRisultati salvati in {output}")


if __name__ == "__main__":
    main()
