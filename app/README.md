# SafeYard — applicativo

Dashboard web per il rilevamento in tempo reale di DPI (casco, gilet) e
carichi sospesi, da video caricati o da webcam collegate al PC del cantiere.
Il backend esegue tutta l'inferenza; il browser mostra soltanto i risultati.

## Struttura

```text
app/
|-- backends.ini         # Elenco dei cantieri: un backend per cantiere
|-- backend/             # Backend Python (FastAPI + WebSocket)
|   |-- __main__.py      #   avvio con "python -m backend"
|   |-- main.py          #   applicazione: endpoint HTTP, WebSocket, file della dashboard
|   |-- config.py        #   percorsi, modelli, classi, soglie: i parametri da modificare
|   |-- models.py        #   caricamento unico dei modelli YOLO
|   |-- detection.py     #   pipeline di inferenza frame per frame
|   |-- ppe_rules.py     #   regole sui DPI (filtro persona, verifica casco e gilet)
|   |-- cameras.py       #   ricerca e apertura delle webcam (Windows, macOS, Linux)
|   |-- uploads.py       #   salvataggio e validazione dei video caricati
|   |-- sites.py         #   lettura di backends.ini
|   |-- streaming.py     #   invio dei frame sul WebSocket, un rilevamento alla volta
|   |-- log.py           #   messaggi [DPI] su console
|-- static/              # Dashboard web, servita dal backend su "/"
|   |-- index.html       #   struttura della pagina
|   |-- css/dashboard.css
|   |-- js/              #   script caricati in ordine da index.html:
|       |-- config.js    #     classi della checklist e colori
|       |-- core.js      #     stato, indirizzi dei backend, helper
|       |-- checklist.js #     checklist degli elementi da rilevare
|       |-- sources.js   #     upload video, scelta cantiere e webcam
|       |-- detection.js #     WebSocket di rilevamento e disegno dei frame
|       |-- canvas.js    #     disegno di bracket ed etichette
|       |-- log.js       #     pannello log ed export JSON
|       |-- main.js      #     avvio della pagina (per ultimo)
|-- uploads/             # Video caricati dalla dashboard (creata all'avvio, non versionata)
```

### Dove intervenire

| Modifica | File |
|---|---|
| Cambiare un modello, una soglia, i parametri di inferenza o della webcam | `backend/config.py` |
| Aggiungere una classe rilevabile | `backend/config.py` (nomi e id), `backend/detection.py` (se usa un modello nuovo), `static/js/config.js` (voce nella checklist) |
| Cambiare le regole di verifica dei DPI | `backend/ppe_rules.py` |
| Supporto webcam / nuove sorgenti video | `backend/cameras.py`, `backend/detection.py` |
| Nuovo endpoint HTTP | `backend/main.py` |
| Aspetto della dashboard | `static/css/dashboard.css`, `static/index.html` |
| Comportamento della dashboard | il file in `static/js/` della sezione interessata |

I pesi dei modelli non stanno qui, ma in [`models/`](../models) nella radice
del repository:

| File | Classi | Nella dashboard |
|---|---|---|
| `models/ppe.pt` | `person`, `helmet`, `vest` | persona, casco, gilet |
| `models/face.pt` | `face` | volto |
| `models/hanging_loads.pt` | carico sospeso | carichi sospesi |

Sul PC server servono quindi le cartelle `app/` e `models/`, più il file
`requirements.txt` della radice.

## Cosa viene rilevato

- **Persona e volto:** rilevati sempre, non disattivabili. Servono come
  riferimento per verificare i DPI.
- **Casco, gilet, guanti:** si attivano dalla checklist. La voce guanti è
  presente nell'interfaccia, ma il modello attuale non ha questa classe.
  - **Filtro persona:** una detection DPI viene tenuta solo se almeno il 75%
    del suo bounding box ricade dentro quello di una persona.
  - **Casco:** deve stare sopra il centro del volto associato e sovrapporsi
    orizzontalmente al volto per almeno metà della propria larghezza. Se il
    volto non viene rilevato la verifica non è possibile e compare un avviso.
  - **Gilet:** almeno metà del suo bounding box deve ricadere nella zona
    centrale del corpo, cioè il 70% centrale della larghezza e la fascia tra
    il 25% e il 75% dell'altezza della persona.
  - **DPI non conformi:** restano visibili in rosso, con la motivazione nel
    log e nell'export.
- **Carichi sospesi:** si attivano dalla checklist e usano un modello
  dedicato. Il modello viene caricato all'avvio, ma esegue inferenza solo se
  la voce è selezionata; altrimenti resta in stand-by e non rallenta
  l'elaborazione. Non essendo un DPI, non passa dal filtro persona.

## Architettura

- **PC server:** uno per cantiere. Esegue il backend, legge le webcam
  collegate via USB ed esegue l'inferenza. Carica i modelli **una sola
  volta** all'avvio, quindi esegue **un rilevamento alla volta**: un secondo
  avvio mentre uno è in corso riceve "Backend occupato".
- **PC display:** apre la dashboard in un browser. Non serve Python, non
  esegue inferenza e non accede mai a webcam.
- **Comunicazione:** il backend invia via WebSocket, per ogni frame,
  l'immagine JPEG e le detection (bounding box, classe, confidence, track ID,
  timestamp). La dashboard si limita a disegnarle.
- **Rete:** PC server e PC display devono stare sulla stessa rete locale, e
  la porta `8000` di ogni PC server deve essere raggiungibile dal PC display.

## Installazione e avvio (PC server)

Il backend funziona su Windows, macOS e Linux.

Prerequisiti:
- Python 3.10–3.12 (3.9 è il minimo; versioni più recenti possono non avere
  ancora tutte le dipendenze);
- per la sorgente live, una o più webcam collegate al PC.

### 1. Installazione (una volta sola)

Dalla radice del repository.

**Windows (PowerShell)**

```powershell
cd C:\percorso\SafeYard
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Se PowerShell blocca `Activate.ps1`, eseguire una volta
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

**macOS / Linux (Terminale)**

```bash
cd /percorso/SafeYard
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### 2. Avvio

Con il venv attivo (`.venv\Scripts\Activate.ps1` su Windows,
`source .venv/bin/activate` su macOS/Linux), dalla cartella `app/`. Il
comando è lo stesso su tutti i sistemi:

```bash
cd app
python -m backend                 # opzioni: --port 8000 --host 0.0.0.0
```

Lasciare il terminale aperto durante l'uso. All'avvio compare
`[DPI] Modelli YOLO caricati in ... s`.

`python -m backend` avvia Uvicorn con le impostazioni corrette. Per
controllare direttamente le opzioni di Uvicorn si può usare il comando
equivalente:

```bash
python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000 --ws websockets-sansio
```

Il parametro `--ws websockets-sansio` è necessario: con l'implementazione
WebSocket di default, il keepalive va in errore mentre il backend invia i
frame.

### 3. Rete: indirizzo IP e firewall

Serve l'IP del PC server sulla rete locale (es. `192.168.1.50`), e la porta
`8000` deve essere aperta in ingresso.

| Sistema | Indirizzo IP | Apertura della porta 8000 |
|---|---|---|
| Windows | `ipconfig` (voce "Indirizzo IPv4") | PowerShell come amministratore: `New-NetFirewallRule -DisplayName "SafeYard Backend" -Direction Inbound -Protocol TCP -LocalPort 8000 -Action Allow` |
| macOS | `ipconfig getifaddr en0` (Wi-Fi/Ethernet principale) | se il firewall è attivo, al primo avvio macOS chiede se consentire le connessioni in ingresso a Python: rispondere **Consenti** (oppure Impostazioni di Sistema > Rete > Firewall > Opzioni) |
| Linux | `hostname -I` | con ufw: `sudo ufw allow 8000/tcp`; con firewalld: `sudo firewall-cmd --add-port=8000/tcp --permanent && sudo firewall-cmd --reload` |

### 4. Webcam: permessi per sistema

- **Windows:** le webcam vengono cercate per indice (0–9), con DirectShow e,
  in alternativa, Media Foundation. In Impostazioni > Privacy e sicurezza >
  Fotocamera deve essere attivo "Consenti alle app desktop di accedere alla
  fotocamera".
- **macOS:** al primo avvio il backend chiede il permesso di usare la
  videocamera per l'app da cui è stato avviato (Terminale, iTerm, VS Code,
  ...): l'avvio attende la risposta. Il permesso viene ricordato. Se è stato
  negato, va riattivato in Impostazioni di Sistema > Privacy e sicurezza >
  Videocamera, poi va riavviato il backend. Le webcam vengono cercate per
  indice (0–9). Su un Mac senza sessione grafica (es. avviato solo via SSH)
  la richiesta non può comparire: concedere il permesso avviando il backend
  una prima volta dal Terminale del Mac.
- **Linux (Ubuntu e altre distribuzioni):** le webcam sono i dispositivi
  `/dev/video*` e compaiono con il nome dichiarato dal driver. L'utente che
  avvia il backend deve appartenere al gruppo `video`:
  `sudo usermod -aG video $USER`, poi uscire e rientrare nella sessione. Con
  `v4l2-ctl --list-devices` (pacchetto `v4l-utils`) si vedono le webcam
  riconosciute dal sistema.

Su tutti i sistemi una webcam compare nell'elenco solo se si apre e
restituisce un'immagine. Se durante una sessione live la webcam smette di
rispondere (es. viene scollegata), la sessione termina dopo circa un
secondo di letture fallite.

Le immagini delle webcam sono specchiate orizzontalmente (effetto specchio,
naturale con la webcam di un portatile). Per telecamere fisse di cantiere
impostare `CAMERA_MIRROR = False` in `backend/config.py`.

### Verifica

Dal PC display (sostituire l'IP con quello del PC server).

**Windows (PowerShell)**

```powershell
Test-NetConnection 192.168.1.50 -Port 8000
Invoke-WebRequest http://192.168.1.50:8000/api/health     # {"status":"ok","device":"cpu"}
Invoke-WebRequest http://192.168.1.50:8000/api/devices    # webcam rilevate sul PC server
```

**macOS / Linux**

```bash
nc -zv 192.168.1.50 8000
curl http://192.168.1.50:8000/api/health                  # {"status":"ok","device":"cpu"}
curl http://192.168.1.50:8000/api/devices                 # webcam rilevate sul PC server
```

`device` vale `cuda` se PyTorch vede una GPU NVIDIA compatibile. Su Mac
l'inferenza gira su CPU.

## Apertura della dashboard

**Consigliato:** sul PC display aprire `http://IP_DEL_PC_SERVER:8000/`. La
pagina è servita dal backend e si collega da sola ad API e WebSocket.

**In alternativa (frontend statico):** servire la cartella `app/static/` da
un'altra macchina con Python, ad esempio con
`python -m http.server 5500 --bind 0.0.0.0` (`python3` su macOS/Linux)
lanciato da `app/static/`, aprendo anche la porta `5500` nel firewall come al
punto 3. Poi aprire:

```text
http://IP_DEL_PC_DISPLAY:5500/index.html?backend=http://IP_DEL_PC_SERVER:8000
```

Il parametro `backend` indica dove trovare API e WebSocket. Non usare
`localhost`: dal PC display indicherebbe il PC display stesso.

## Configurazione dei cantieri (`backends.ini`)

```ini
[cantiere_1]
name = Cantiere 1
url = http://192.168.1.50:8000

[cantiere_2]
name = Cantiere 2
url = http://192.168.1.60:8000
```

- **Sezioni:** ogni sezione è un backend. `url` è obbligatorio, `name` è il
  nome mostrato nel menu ed è facoltativo.
- **Se cambia l'IP di una macchina si modifica solo questo file.** Viene
  riletto a ogni caricamento della dashboard, quindi non serve riavviare il
  backend.
- **Indirizzi:** usare l'IP reale della macchina, non `localhost` /
  `127.0.0.1`, perché gli indirizzi vengono usati dal browser del PC display.
- **Dove serve il file:** solo sul backend da cui si apre la dashboard. Senza
  `backends.ini` la dashboard usa soltanto quel backend.
- **Backend non raggiungibili:** compaiono come `(offline)` e non bloccano
  gli altri.
- **Dove avviene l'elaborazione:** il rilevamento live gira sul backend del
  cantiere scelto, mentre il video caricato viene elaborato dal backend da
  cui è stata aperta la dashboard.

## Utilizzo

### Video caricato

1. Scheda **Carica video**: trascinare un file (mp4, mov, avi, mkv, webm) o
   selezionarlo.
2. Attendere il termine del caricamento.
3. Selezionare gli elementi da rilevare.
4. Premere **Avvia rilevamento**. Per interrompere, **Ferma rilevamento**.

### Sorgente live

1. Scheda **Sorgente live**: scegliere il **cantiere**, poi il
   **dispositivo** (le webcam che quel backend ha rilevato).
2. Premere **Connetti al dispositivo**: la selezione viene segnata come
   pronta, la webcam si apre all'avvio del rilevamento.
3. Selezionare gli elementi da rilevare e premere **Avvia rilevamento**.

Come vengono trovate le webcam:
- **Ricerca:** il backend le cerca con OpenCV a ogni richiesta di
  `/api/devices`. Su Windows e macOS prova gli indici 0–9 e si ferma dopo 3
  indici consecutivi non apribili; su Linux prova i `/dev/video*`. Il pulsante
  **Aggiorna elenco dispositivi** ripete la ricerca.
- **Durante un rilevamento:** la webcam in uso è occupata, quindi viene
  restituita l'ultima scansione (`"busy": true`).
- **Webcam occupate:** una webcam usata da un'altra applicazione (Teams,
  Zoom, ...) non è apribile e non compare.
- **Sorgenti accettate:** il backend accetta solo gli id restituiti da
  `/api/devices` (indice o `/dev/videoN`) e, per i video, solo file in
  `uploads/`. Le telecamere IP (RTSP/MJPEG) non sono supportate.

## Diagnostica

Messaggi attesi nel terminale del backend all'avvio di un rilevamento:

```text
[DPI] WebSocket detection connesso
[DPI] Configurazione ricevuta: source_type=camera, source=0, classes=['casco']
[DPI] Avvio inferenza sorgente
```

A fine video compare `[DPI] Inferenza completata`. In caso di problemi
compare una riga `[DPI] ERRORE ...` con la causa, mostrata anche nella
dashboard.

| Problema | Cosa controllare |
|---|---|
| Nessun messaggio WebSocket | IP, firewall, parametro `backend` nell'URL |
| Un dispositivo non compare | webcam collegata al PC server (non al display), nessun'altra app la usa, permessi videocamera (macOS) o gruppo `video` (Linux), **Aggiorna elenco dispositivi**, `GET /api/devices` |
| Il rilevamento non parte | almeno un elemento selezionato, backend ancora attivo, ricarica con `Ctrl+F5` |
| "Backend occupato" | c'è già un rilevamento attivo su quel backend, anche da un altro display: fermarlo. Dopo uno Stop/Start rapido il backend attende fino a 5 s |
| Cantiere "(offline)" | PC acceso e backend avviato, IP/porta in `backends.ini`, firewall; con la dashboard in HTTPS e i backend in HTTP il browser blocca le richieste |
| "Checkpoint non trovato" | la cartella `models/` deve stare accanto ad `app/` con i tre file `.pt` |
| Il backend non parte | venv attivo e terminale nella cartella `app/`: `python -c "import fastapi, uvicorn, torch, cv2, ultralytics"` |
| Porta 8000 occupata | avviare Uvicorn su un'altra porta e aggiornarla in `backends.ini` e nell'URL della dashboard |

Per fermare il backend: `Ctrl+C` nel terminale di Uvicorn.
