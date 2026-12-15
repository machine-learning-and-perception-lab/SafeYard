# Carichi sospesi — training

Addestramento del detector di **carichi sospesi** usato dall'applicativo
(classe `carico_sospeso` nella dashboard).

- Dataset: HangCon, label `exp3`, classe `2 = Hanging object with rope`
  (rimappata a classe unica `0`)
- Modello di partenza: `yolov8m-worldv2.pt` (YOLO-World v2, medium)
- Pesi pubblicati: [`models/hanging_loads.pt`](../../models/hanging_loads.pt)

Il training usa `single_cls=True`, quindi nel checkpoint la classe si chiama
`item` e non `--class-name` di `prepare_dataset.py`. Non è un problema:
l'applicativo rinomina comunque ogni detection di questo modello in
`carico_sospeso`.

## Struttura

```text
training/hanging_loads/
|-- prepare_dataset.py   # HangCon -> dataset YOLO a classe singola + hangcon_cls2.yaml
|-- train.py             # fine-tuning (single_cls), salva in runs/<nome>/
|-- evaluate.py          # metriche sul test set, salva in runs/eval/<nome>/
|-- runs/                # artefatti dei training (grafici, results.csv, last.pt)
    |-- yolov8m-worldv2_cls2/   # run da cui proviene models/hanging_loads.pt
```

Di ogni run in `runs/` si versionano configurazione (`args.yaml`), metriche
(`results.csv`) e grafici. Pesi e immagini di debug restano fuori dal
repository. Il checkpoint migliore di una run **non** resta in `runs/`: viene
spostato in `models/`, unico punto da cui l'applicativo carica i pesi.

## Installazione

Dalla radice del repository:

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows (PowerShell): .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Il training richiede una GPU NVIDIA (`--device 0`, default). Senza GPU,
passare `--device cpu`: funziona, ma è molto lento.

## Utilizzo

Dalla cartella `training/hanging_loads/`:

```bash
# 1. Preparazione del dataset (symlink alle immagini, label filtrate)
python prepare_dataset.py --src /data/HangCon --out /data/HangCon_cls2

# 2. Training (configurazione della run pubblicata)
python train.py --data /data/HangCon_cls2/hangcon_cls2.yaml \
                --model yolov8m-worldv2.pt --epochs 100 --batch 8

# 3. Valutazione sul test set
python evaluate.py --weights runs/yolov8m-worldv2_cls2/weights/best.pt \
                   --data /data/HangCon_cls2/hangcon_cls2.yaml

# 4. Pubblicazione dei pesi per l'applicativo
mv runs/yolov8m-worldv2_cls2/weights/best.pt ../../models/hanging_loads.pt
```

Per riprendere un training interrotto:
`python train.py --resume runs/<nome>/weights/last.pt`.

## Risultati della run pubblicata

`yolov8m-worldv2_cls2`: 100 epoche, imgsz 640, batch 8. Miglior epoca sul
validation set (fitness Ultralytics) = 75:

| Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|
| 0.927 | 0.931 | 0.953 | 0.803 |

Le metriche sul test set si ottengono con `evaluate.py` (passo 3).
