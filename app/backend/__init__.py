"""Backend di SafeYard: API FastAPI + WebSocket di rilevamento.

Carica all'avvio i modelli YOLO da models/, serve la dashboard (app/static/)
ed esegue l'inferenza sui video caricati o sulle webcam collegate a questo
PC, inviando al browser frame e detection.

Moduli, nell'ordine in cui interviene ciascuno:
    config.py     percorsi, modelli, classi, soglie: i parametri da toccare
    log.py        messaggi su console con prefisso [DPI]
    models.py     caricamento unico dei modelli YOLO e reset tra sessioni
    sites.py      lettura di backends.ini (elenco dei cantieri)
    cameras.py    ricerca e apertura delle webcam (Windows, macOS, Linux)
    uploads.py    salvataggio e validazione dei video caricati
    detection.py  pipeline di inferenza frame per frame
    ppe_rules.py  regole sui DPI: filtro persona, verifica casco e gilet
    streaming.py  invio dei frame sul WebSocket, un rilevamento alla volta
    main.py       applicazione FastAPI: endpoint HTTP, WebSocket, file statici

Avvio, dalla cartella app/:
    python -m backend                                   # host 0.0.0.0, porta 8000
    python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000 --ws websockets-sansio
"""
