# Federated learning — modello PPE (Flower + YOLO-World)

Simulazione dell'addestramento **federato** del modello PPE (classi `person`,
`helmet`, `vest`) su due client, con [Flower](https://flower.ai/), e confronto
con il modello addestrato in modo **centralizzato** usato dall'applicativo
([`models/ppe.pt`](../../models/ppe.pt), run in
[`training/ppe/runs/yoloworld_finetuned`](../ppe/runs/yoloworld_finetuned)).

Ogni client rappresenta un cantiere: allena il modello sui propri dati e
condivide con il server solo i pesi, mai le immagini.

Il codice è indipendente dall'applicativo: legge soltanto `models/ppe.pt` per
il confronto finale.

## Struttura

```text
training/federated_learning/
|-- prepare_data.py      # 1. divide il dataset PPE tra i client, referenzia il test CHVG
|-- run_simulation.py    # 2. avvia la simulazione (entry point da riga di comando)
|-- server_app.py        #    Flower ServerApp: round, aggregazione, salvataggio modelli globali
|-- client_app.py        #    Flower ClientApp: training e validazione locale di un client
|-- fl_config.py         #    configurazione del run (variabili FL_*) e schedule del learning rate
|-- fl_data.py           #    dati dei client: split per modalita' e per fonte (noniid)
|-- fl_model.py          #    caricamento dei checkpoint e conversione dei pesi per Flower
|-- evaluate_global.py   # 3. valuta il modello globale sul test set (e confronta con models/ppe.pt)
|-- federated_data/      # dati dei client, generati da prepare_data.py   (non versionato)
|-- base_models/         # checkpoint di partenza, es. yolov8m-worldv2.pt  (non versionato)
|-- runs/                # output delle simulazioni e delle valutazioni
```

Solo i tre script numerati si lanciano a mano. `server_app.py`,
`client_app.py` e i moduli `fl_*.py` vengono caricati da `run_simulation.py`.

## Installazione

Dalla radice del repository (su Windows usare WSL2, perché Ray, su cui si
basa la simulazione Flower, ha supporto limitato su Windows nativo):

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Il checkpoint di partenza va messo in `base_models/yolov8m-worldv2.pt`
(oppure indicato con `--base-model`).

## Utilizzo

Tutti i comandi vanno lanciati dalla cartella `training/federated_learning/`.

### 1. Preparazione dei dati

Train e val del dataset PPE vengono divisi tra i client senza
sovrapposizioni. Il test CHVG viene solo referenziato, senza copiare le
immagini:

```bash
python prepare_data.py \
    --train-dir <PPE>/train --val-dir <PPE>/val \
    --test-dir <CHVG>/imagesTEST/images \
    --test-labels-dir <CHVG>/labels_TEST/labels \
    --output federated_data --num-clients 2
```

Risultato atteso: 926+926 immagini di train, 231+232 di val per client e
500 di test CHVG. Per rigenerare solo il test aggiungi `--only-test` e
ometti `--train-dir`/`--val-dir`.

### 2. Training federato

```bash
python run_simulation.py --strategy fedavg  --gpus 0,1
python run_simulation.py --strategy fedprox --gpus 0,1

# varianti con dati condivisi (vedi "Modalità dei dati")
python run_simulation.py --strategy fedavg --data-mode shared     --gpus 0,1
python run_simulation.py --strategy fedavg --data-mode shared-val --gpus 2,3

# split non-IID per fonte
python run_simulation.py --strategy fedavg --data-mode noniid --gpus 4,5
python run_simulation.py --strategy fedavg --data-mode noniid --split-ratio 80/20 --gpus 4,5

# prova veloce della pipeline: 2 round da 1 epoca sul 10% dei dati
python run_simulation.py --run-name smoke --rounds 2 --local-epochs 1 --fraction 0.1 --gpus 0,1
```

- **`--gpus 0,1`:** ogni client usa una GPU intera e i client allenano in
  parallelo.
- **Cartella della run:** ogni run scrive in `runs/<run-name>/`. Il nome di
  default è la strategia, seguita dalla modalità dei dati se diversa da
  `split` (es. `fedavg_shared`). Lo script si ferma se la cartella contiene
  già una run: usa `--run-name` oppure `--overwrite`.
- **Senza GPU:** lo script si ferma. Per forzare la CPU usa `--allow-cpu`.
- **Elenco completo dei parametri:** `python run_simulation.py --help`.

### 3. Valutazione sul test CHVG

```bash
python evaluate_global.py --run fedavg --compare-backend
```

Valuta `best_global.pt` (oppure `--round N`) e, con `--compare-backend`,
anche `models/ppe.pt`, sullo stesso test set. Stampa mAP50, mAP50-95,
precision, recall e mAP per classe. I risultati vengono salvati in
`runs/<run-name>/test_best_global.json`.

### Output

```text
runs/<run-name>/
|-- global_model/global_round_<N>.pt   modello globale dopo ogni round
|-- global_model/best_global.pt        miglior modello globale sul val federato
|-- history.json                       metriche di val per round
|-- run_config.json                    configurazione usata
|-- test_best_global.json              metriche sul test (evaluate_global.py)
|-- data/client_<id>.yaml              dati dei client (solo shared / shared-val / noniid)
|-- data/split.json                    fonti e classi per client (solo noniid)
|-- client/client_<id>/round_<N>/      log del training locale di Ultralytics
runs/eval/<checkpoint>/                grafici di validazione di evaluate_global.py
```

## Come funziona un round

1. Il server manda i pesi del modello globale ai client.
2. Ogni client allena per `--local-epochs` epoche sui propri dati, su una GPU
   dedicata, con il learning rate del tratto corrispondente dello schedule
   globale.
3. I client rimandano solo i pesi. Di default sono quelli dell'ultima epoca
   (`--client-checkpoint last`), in alternativa i migliori sul val locale
   (`best`).
4. Il server li combina secondo `--strategy` e salva il nuovo modello globale.
5. Ogni client valuta il modello globale sul proprio val. Il server fa la
   media pesata e, se il risultato è il migliore finora, copia il modello in
   `best_global.pt`.

Strategie (`--strategy`):
- **`fedavg`:** media pesata sul numero di immagini.
- **`fedprox`:** media come FedAvg, ma ogni client aggiunge alla loss
  `mu/2 * ||w - w_globale||^2` (`--proximal-mu`, default 0.01). Il termine
  limita quanto i pesi locali si allontanano dal modello globale.
- **`fedavgm`:** FedAvg con momento lato server (`--server-lr`,
  `--server-momentum`, default 1.0 e 0.9).

## Confronto con il training centralizzato

| | Centralizzato (`models/ppe.pt`) | Federato |
|---|---|---|
| Modello di partenza | `yolov8m-worldv2.pt` | `base_models/yolov8m-worldv2.pt` (stesso) |
| Dati di train/val | PPE (tutto) | PPE diviso tra 2 client senza sovrapposizioni |
| Epoche | 100 | 20 round x 5 epoche locali = 100 per client |
| Ottimizzatore | MuSGD lr0=0.01, lrf=0.01 (scelto da `optimizer=auto`) | stesso, schedule globale ricostruito round per round |
| Warmup / close_mosaic | 3 epoche / ultime 10 epoche | solo nel round 1 / ultimi 2 round |
| Scelta del modello | `best.pt` sul val | `best_global.pt`: miglior round sul val federato |
| Test | CHVG (500 immagini, mai viste da nessuno) | CHVG |

Il modello federato parte dallo stesso checkpoint *pre-trained* del modello
centralizzato, **non** da `models/ppe.pt`. Quel modello ha già visto tutte le
immagini di train di entrambi i client: partire da lì non misurerebbe il
federated learning, ma solo "altre 100 epoche" sugli stessi dati. Se serve
comunque, passa `--base-model ../../models/ppe.pt`.

## Modalità dei dati (`--data-mode`)

Tutte le modalità partono da `federated_data/`. Le varianti non copiano
immagini: creano link simbolici in `runs/<run>/data/`.

| `--data-mode` | Train per client | Val per client | Nome run di default |
|---|---|---|---|
| `split` (default) | il proprio (926) | il proprio (231/232) | `fedavg`, `fedprox`, ... |
| `shared` | tutto il train PPE (1852) | tutto il val PPE (463) | `fedavg_shared`, ... |
| `shared-val` | il proprio (926) | tutto il val PPE (463) | `fedavg_sharedval`, ... |
| `noniid` | diviso per **fonte** (default 50/50) | tutto il val PPE (463) | `fedavg_noniid`, `fedavg_noniid_80-20`, ... |

Cosa isola ciascun confronto:
- **centralizzato vs `shared`:** il costo del meccanismo federato (media dei
  pesi, ottimizzatore che riparte a ogni round) a parità di dati;
- **`shared` vs `shared-val`:** l'effetto della divisione dei dati di train;
- **`noniid` vs `shared-val`:** l'effetto di dati non-IID (fonti diverse per
  client) rispetto a una divisione casuale, a parità di val;
- **`shared-val` vs `split`:** l'effetto di validare sul val locale di ogni
  client invece che su un val comune.

Con un val condiviso il modello globale viene valutato da un solo client per
round, perché gli altri otterrebbero gli stessi numeri. In `shared` i client
hanno seed diversi, quindi augmentation diverse, e la media dei pesi non è
banale. Un round in `shared` dura circa il doppio, perché ogni client allena
su tutto il train.

### Split non-IID per fonte (`--data-mode noniid`)

Il train PPE unisce immagini di provenienze diverse, riconoscibili dal nome
del file (`SOURCE_RULES` in `fl_data.py`):

- `ppe_*`: dataset PPE pubblico;
- `Video*_*`: frame di videocamera;
- `image_*`;
- immagini COCO (`000000xxxxxx`);
- `WIN_20220621*` / `20220621_*`: webcam;
- `KakaoTalk_*`;
- `boots*`;
- una famiglia con nomi tipo `Aitin0036` / `Twalv0282`;
- `misc`: tutto il resto (foto web sparse).

Ogni fonte va **interamente** a un solo client, comprese le copie di
augmentation di Roboflow della stessa immagine. Così i client differiscono
per dominio (telecamere, scene) e per proporzione delle classi, come due
cantieri reali.

`--split-ratio` fissa la quota di train per client: `50/50` di default,
`80/20` = 80% a client_0. Tra tutte le assegnazioni possibili delle fonti si
sceglie quella più vicina alla quota richiesta. Le fonti sono indivisibili,
quindi la quota è approssimata.

Lo split è deterministico. Quello ottenuto (fonti, immagini e classi per
client) viene stampato all'avvio e salvato in `runs/<run>/data/split.json`.
Con i dati attuali:

| `--split-ratio` | client_0 | client_1 |
|---|---|---|
| 50/50 | 924 img: ppe, misc, webcam, kakaotalk (helmet 35%) | 928 img: video, image, coco, numwords, boots (helmet 20%) |
| 80/20 | 1487 img: ppe, video, image, numwords, webcam, kakaotalk, boots | 365 img: coco, misc (person 61%, helmet 12%) |

FedAvg pesa i client sul numero di immagini, quindi con 80/20 client_0 conta
per l'80% nella media.

## Limiti

- **Copie di augmentation tra train e val:** 109 immagini sorgente del PPE
  compaiono (con hash Roboflow diversi) sia nel train sia nel val. Il
  problema riguarda allo stesso modo tutte le run e il modello centralizzato;
  il test CHVG è esterno e non ne è toccato.
- **"Loss" nel metodo `evaluate`:** Ultralytics non espone una loss scalare
  da `model.val()`, quindi il client restituisce `1 - mAP50` come proxy per
  Flower. Le metriche che contano sono in `history.json`.
- **Stato dell'ottimizzatore ed EMA:** ripartono a ogni round, cioè i client
  non conservano il momento tra un round e l'altro. È il comportamento
  standard di FedAvg.
- **Dati IID:** in `split` la divisione tra client è casuale, quindi le
  distribuzioni sono simili. FedProx e FedAvgM danno di solito benefici
  maggiori con dati non-IID (vedi `--data-mode noniid`).
- **Simulazione locale:** per un deployment reale su più macchine la
  struttura `client_app.py` / `server_app.py` resta la stessa. Cambia solo il
  lancio (`flwr run` verso un `SuperLink` / `SuperNode`).
