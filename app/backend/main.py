"""Applicazione FastAPI: endpoint HTTP, WebSocket di rilevamento e dashboard.

Endpoint:
    GET  /               dashboard web (file in app/static/)
    GET  /api/health     stato del backend e device di inferenza (cpu/cuda)
    GET  /api/backends   elenco dei cantieri da backends.ini
    GET  /api/devices    webcam rilevate su questo PC
    POST /api/upload     caricamento di un video in uploads/
    WS   /ws/detection   sessione di rilevamento: il client invia la config
                         (JSON), il backend risponde con "started", un
                         messaggio "frame" per frame e infine "completed"
                         oppure "error"
"""
from __future__ import annotations

import asyncio
import configparser
import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, File, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from .cameras import available_cameras, parse_camera_id, request_camera_permission
from .config import DETECTION_LOCK_TIMEOUT_S, STATIC_ROOT, UPLOADS_ROOT
from .detection import run_detection
from .log import log
from .models import load_models
from .sites import load_backends
from .streaming import acquire_detection_slot, stream_frames
from .uploads import save_upload


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Il lock va creato dentro l'event loop in esecuzione.
    _app.state.detection_lock = asyncio.Lock()
    UPLOADS_ROOT.mkdir(exist_ok=True)
    request_camera_permission()  # solo macOS, deve girare nel thread principale
    try:
        load_models()
    except Exception as exc:
        # Il backend parte comunque (catalogo cantieri, health, ...): l'errore
        # viene ripetuto al client quando prova ad avviare un rilevamento.
        log(f"ERRORE caricamento modelli all'avvio: {type(exc).__name__}: {exc}")
    yield


app = FastAPI(title="SafeYard API", version="0.1.0", lifespan=lifespan)
# La dashboard puo' essere aperta da un backend e parlare con quelli degli
# altri cantieri: servono richieste cross-origin.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def revalidate_dashboard_files(request: Request, call_next):
    """Il browser deve ricontrollare HTML/CSS/JS a ogni caricamento: dopo un
    aggiornamento del backend la dashboard non resta alla versione in cache."""
    response = await call_next(request)
    if not request.url.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-cache"
    return response


def detection_active() -> bool:
    lock = getattr(app.state, "detection_lock", None)
    return lock is not None and lock.locked()


# ------------------------------------------------------------------
# API HTTP
# ------------------------------------------------------------------
@app.get("/api/health")
def health() -> dict[str, Any]:
    import torch

    return {"status": "ok", "device": "cuda" if torch.cuda.is_available() else "cpu"}


@app.get("/api/backends")
def backends() -> list[dict[str, str]]:
    """Elenco dei backend (uno per cantiere) per la dashboard."""
    try:
        return load_backends()
    except configparser.Error as exc:
        raise HTTPException(status_code=500, detail=f"backends.ini non valido: {exc}")


@app.get("/api/devices")
def devices() -> dict[str, Any]:
    """Webcam utilizzabili su questo backend, rilevate automaticamente."""
    busy = detection_active()
    return {"cameras": available_cameras(busy), "busy": busy}


@app.post("/api/upload")
async def upload_video(file: UploadFile = File(...)) -> dict[str, str]:
    try:
        return await save_upload(file)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


# ------------------------------------------------------------------
# WebSocket di rilevamento
# ------------------------------------------------------------------
@app.websocket("/ws/detection")
async def detection_socket(websocket: WebSocket) -> None:
    await websocket.accept()
    log("WebSocket detection connesso")
    lock: asyncio.Lock = websocket.app.state.detection_lock
    try:
        config = json.loads(await websocket.receive_text())
        log(
            f"Configurazione ricevuta: source_type={config.get('source_type')}, "
            f"source={config.get('source')}, classes={config.get('classes', [])}"
        )

        if "source" not in config:
            raise ValueError("Sorgente mancante: ricarica la dashboard (Ctrl+F5).")
        # Webcam locale: solo gli id restituiti da /api/devices, mai indirizzi arbitrari.
        if config.get("source_type") == "camera":
            parse_camera_id(config["source"])

        # I modelli sono condivisi: un solo rilevamento alla volta per backend.
        if not await acquire_detection_slot(lock, DETECTION_LOCK_TIMEOUT_S):
            raise RuntimeError(
                "Backend occupato: c'e' gia' un rilevamento in corso su questo cantiere. "
                "Fermalo e riprova."
            )
        frames = None
        # L'inferenza YOLO e' bloccante: gira in un thread dedicato (uno solo,
        # cosi' next() e close() del generatore non si sovrappongono mai) e
        # l'event loop resta libero per WebSocket, ping e /api/health.
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="dpi-infer")
        loop = asyncio.get_running_loop()
        try:
            await websocket.send_json({"type": "started"})
            log("Avvio inferenza sorgente")
            frames = run_detection(config)
            await stream_frames(websocket, loop, executor, frames)
            await websocket.send_json({"type": "completed"})
            log("Inferenza completata")
        finally:
            try:
                if frames is not None:
                    # rilascia webcam/video prima di liberare lo slot (nello
                    # stesso thread, dopo l'eventuale next() ancora in corso)
                    await loop.run_in_executor(executor, frames.close)
            finally:
                executor.shutdown(wait=False)
                lock.release()
    except WebSocketDisconnect:
        log("WebSocket detection disconnesso dal client")
        return
    except Exception as exc:
        log(f"ERRORE detection: {type(exc).__name__}: {exc}")
        try:
            await websocket.send_json({"type": "error", "message": str(exc)})
        except Exception:
            pass
        await websocket.close(code=1011)


# ------------------------------------------------------------------
# Dashboard: montata per ultima, cosi' le route /api e /ws hanno la
# precedenza. "/" serve static/index.html.
# ------------------------------------------------------------------
app.mount("/", StaticFiles(directory=STATIC_ROOT, html=True), name="dashboard")
