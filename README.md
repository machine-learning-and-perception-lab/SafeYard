# SafeYard

Sistema di visione artificiale per la sicurezza nei cantieri. Rileva in tempo
reale, da video caricati o da webcam:

- **dispositivi di protezione individuale (DPI):** casco e gilet, con verifica
  del corretto indossamento;
- **carichi sospesi.**

Il repository contiene l'applicativo (backend di inferenza + dashboard web) e
il codice usato per addestrare i modelli.

## Struttura

```text
SafeYard/
|-- README.md
|-- requirements.txt            # Dipendenze di tutto il progetto (app + training)
|-- app/                        # Applicativo: backend FastAPI + dashboard web
|-- models/                     # Pesi dei modelli usati dall'applicativo (unica copia)
|   |-- ppe.pt
|   |-- face.pt
|   |-- hanging_loads.pt
|-- training/                   # Codice di addestramento, un modello per cartella
    |-- ppe/                    # DPI: training centralizzato (run di models/ppe.pt)
    |-- federated_learning/     # DPI: training federato (Flower) e confronto col centralizzato
    |-- hanging_loads/          # Carichi sospesi: preparazione dati, training, valutazione
```

Applicativo e training sono indipendenti e hanno in comune solo `models/`.
L'applicativo legge i pesi da lì. Il training salva i propri risultati in
`training/<modello>/runs/`, e il checkpoint scelto viene spostato in
`models/` per essere usato dall'applicativo.

Ogni cartella ha un README con i dettagli su cosa contiene e come si usa.

## Modelli

| File | Architettura | Classi | Origine |
|---|---|---|---|
| `models/ppe.pt` | YOLO-World v2 (m), fine-tuned | `person`, `helmet`, `vest` | [`training/ppe`](training/ppe) |
| `models/face.pt` | YOLOv8l-face, pre-addestrato | `face` | esterno, non addestrato in questo repository |
| `models/hanging_loads.pt` | YOLO-World v2 (m), fine-tuned su HangCon | carico sospeso (classe singola) | [`training/hanging_loads`](training/hanging_loads) |

Il modello del volto serve all'applicativo per verificare che il casco sia
indossato correttamente, cioè sopra il volto.

## Installazione

Consigliato Python 3.10–3.12 (minimo 3.9). Dalla radice del repository.

**Windows (PowerShell)**

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Un solo ambiente copre sia l'applicativo sia il training. Il training
federato su Windows va eseguito da WSL2: vedi
[`training/federated_learning`](training/federated_learning/README.md).

## Utilizzo

- **Applicativo:** con il venv attivo, su qualsiasi sistema:

  ```bash
  cd app
  python -m backend
  ```

  poi aprire `http://localhost:8000` nel browser (da un altro PC:
  `http://IP_DEL_SERVER:8000`). Rete, firewall, webcam e configurazione dei
  cantieri sono descritti in [`app/README.md`](app/README.md). Sul PC server
  servono `app/`, `models/` e `requirements.txt`.
- **Training:** segui il README del modello da addestrare:
  - [`training/ppe`](training/ppe/README.md): DPI, training centralizzato;
  - [`training/federated_learning`](training/federated_learning/README.md):
    DPI, training federato;
  - [`training/hanging_loads`](training/hanging_loads/README.md): carichi
    sospesi.

I dataset (PPE, CHVG, HangCon) non sono inclusi nel repository: i percorsi si
passano agli script da riga di comando.
