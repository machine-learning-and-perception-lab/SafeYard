"""Modelli YOLO: caricati UNA sola volta all'avvio del backend e condivisi da
tutte le sessioni di rilevamento.

Per questo a ogni sessione detection.run_detection() azzera il tracker
(reset_tracking) e a fine sessione chiude la sorgente rimasta aperta nel
predictor (release_source), e il WebSocket ammette un solo rilevamento alla
volta (vedi streaming.py).
"""
from __future__ import annotations

import time
from typing import Any

from .config import FACE_MODEL_PATH, HANGING_MODEL_PATH, PPE_MODEL_PATH
from .log import log

_models: dict[str, Any] = {}


def load_models() -> dict[str, Any]:
    """Restituisce i modelli in memoria ("ppe", "face", "hanging"),
    caricandoli solo la prima volta."""
    if _models:
        return _models
    from ultralytics import YOLO

    for model_path in (PPE_MODEL_PATH, FACE_MODEL_PATH, HANGING_MODEL_PATH):
        if not model_path.is_file():
            raise FileNotFoundError(f"Checkpoint non trovato: {model_path}")

    started = time.perf_counter()
    _models.update({
        "ppe": YOLO(str(PPE_MODEL_PATH)),
        "face": YOLO(str(FACE_MODEL_PATH)),
        "hanging": YOLO(str(HANGING_MODEL_PATH)),
    })
    log(f"Modelli YOLO caricati in {time.perf_counter() - started:.1f} s")
    return _models


def reset_tracking(model: Any) -> None:
    """I modelli sono condivisi tra le sessioni: azzera lo stato del tracker
    (ID e tracce) cosi' ogni sessione riparte da zero."""
    predictor = getattr(model, "predictor", None)
    for tracker in getattr(predictor, "trackers", None) or []:
        tracker.reset()


def release_source(model: Any) -> None:
    """Chiude la sorgente rimasta nel predictor condiviso (es. il video in
    lettura), che altrimenti resterebbe aperta fino alla sessione successiva."""
    predictor = getattr(model, "predictor", None)
    dataset = getattr(predictor, "dataset", None)
    if dataset is None:
        return
    close = getattr(dataset, "close", None)
    if callable(close):
        try:
            close()
        except Exception as exc:
            log(f"Chiusura sorgente: {type(exc).__name__}: {exc}")
    predictor.dataset = None
