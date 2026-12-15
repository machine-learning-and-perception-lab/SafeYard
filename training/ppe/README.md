# PPE (casco, gilet) — training centralizzato

Modello di rilevamento dei dispositivi di protezione individuale usato
dall'applicativo: classi `person`, `helmet`, `vest`.

- Modello di partenza: `yolov8m-worldv2.pt` (YOLO-World v2, medium)
- Pesi pubblicati: [`models/ppe.pt`](../../models/ppe.pt)
- Versione federata dello stesso training:
  [`training/federated_learning`](../federated_learning)

## Struttura

```text
training/ppe/
|-- runs/
    |-- yoloworld_finetuned/   # run da cui proviene models/ppe.pt
        |-- args.yaml          # configurazione completa del training Ultralytics
        |-- results.csv        # metriche di train/val per epoca
```

Il training è stato eseguito con la CLI/API standard di Ultralytics
(`model.train(...)`) con i parametri di `args.yaml`: 100 epoche, imgsz 640,
batch 16, `optimizer=auto` (MuSGD), lr0 0.01, lrf 0.01. Il checkpoint
migliore (`best.pt`) è stato spostato in `models/ppe.pt`.

## Risultati della run pubblicata

Miglior epoca sul validation set (fitness Ultralytics) = 83:

| Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|
| 0.915 | 0.858 | 0.915 | 0.642 |

Per le metriche sul test set CHVG, a confronto con il modello federato, vedi
`evaluate_global.py --compare-backend` in
[`training/federated_learning`](../federated_learning).
