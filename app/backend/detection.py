"""Pipeline di rilevamento: per ogni frame della sorgente (video caricato o
webcam) esegue i modelli, applica le regole sui DPI e produce il messaggio da
inviare alla dashboard.

Per ogni frame:
    1. modello PPE con tracking (persona, casco, gilet), filtrato sulle classi scelte;
    2. modello volti (sempre attivo, serve alla verifica del casco);
    3. regole sui DPI (ppe_rules.py);
    4. modello carichi sospesi, solo se la classe e' selezionata.

Messaggio prodotto (uno per frame):
    {"type": "frame", "frame_id", "timestamp_s", "source_size": [w, h],
     "detections": [{"track_id", "class_id", "class_name", "confidence",
                     "bbox": [x, y, w, h], "wearing_status"?, "warning"?}],
     "image": <JPEG base64>}
"""
from __future__ import annotations

import base64
import time
from functools import lru_cache
from typing import Any, Iterator

import cv2

from .cameras import camera_open_error, open_camera, parse_camera_id
from .config import (
    ALWAYS_TRACKED_CLASSES,
    CAMERA_MAX_READ_FAILURES,
    CAMERA_MIRROR,
    CLASS_LABELS,
    DEFAULT_CONF,
    DEFAULT_IMGSZ,
    DEFAULT_IOU,
    DEFAULT_TRACKER,
    FACE_CLASS_ID,
    HANGING_CLASS,
    HANGING_CLASS_ID,
    STREAM_JPEG_QUALITY,
    STREAM_MAX_WIDTH,
)
from .log import log
from .models import load_models, release_source, reset_tracking
from .ppe_rules import evaluate_ppe_wearing, filter_dpi_by_person_overlap
from .uploads import resolve_upload_path

CAMERA_RETRY_DELAY_S = 0.03


# ------------------------------------------------------------------
# Inferenza
# ------------------------------------------------------------------
@lru_cache(maxsize=1)
def _use_half_precision() -> bool:
    """Half precision (fp16) solo su GPU CUDA."""
    import torch

    return torch.cuda.is_available()


def _track_options(config: dict[str, Any]) -> dict[str, Any]:
    """Parametri di model.track() comuni a tutti i modelli, dalla config
    inviata dalla dashboard (con i default di config.py)."""
    return {
        "tracker": config.get("tracker", DEFAULT_TRACKER),
        "imgsz": int(config.get("imgsz", DEFAULT_IMGSZ)),
        "conf": float(config.get("conf", DEFAULT_CONF)),
        "iou": float(config.get("iou", DEFAULT_IOU)),
        "persist": True,
        "half": _use_half_precision(),
        "verbose": False,
    }


def _track_frame(model: Any, frame: Any, config: dict[str, Any]) -> Any:
    return model.track(source=frame, **_track_options(config))[0]


def detection_rows(result: Any, names: dict[int, str]) -> list[dict[str, Any]]:
    """Risultato Ultralytics -> lista di detection per la dashboard, con il
    nome di classe tradotto (CLASS_LABELS) e bbox [x, y, larghezza, altezza]."""
    if result.boxes is None or len(result.boxes) == 0:
        return []

    boxes = result.boxes
    ids = boxes.id.cpu().numpy().astype(int).tolist() if boxes.id is not None else [-1] * len(boxes)
    rows = []
    for bbox, cls_id, confidence, track_id in zip(
        boxes.xyxy.cpu().numpy(),
        boxes.cls.cpu().numpy().astype(int),
        boxes.conf.cpu().numpy(),
        ids,
    ):
        x1, y1, x2, y2 = [round(float(value), 1) for value in bbox]
        rows.append(
            {
                "track_id": track_id,
                "class_id": int(cls_id),
                "class_name": CLASS_LABELS.get(names.get(int(cls_id), str(cls_id)), str(cls_id)),
                "confidence": round(float(confidence), 4),
                "bbox": [x1, y1, round(x2 - x1, 1), round(y2 - y1, 1)],
            }
        )
    return rows


def detect_faces(face_model: Any, frame: Any, config: dict[str, Any]) -> list[dict[str, Any]]:
    rows = detection_rows(_track_frame(face_model, frame, config), face_model.names)
    return [{**row, "class_id": FACE_CLASS_ID} for row in rows]


def detect_hanging_loads(hanging_model: Any, frame: Any, config: dict[str, Any]) -> list[dict[str, Any]]:
    """Carichi sospesi: modello a classe singola, qualunque sia il nome della
    classe nel checkpoint viene esposta come HANGING_CLASS. Non e' un DPI,
    quindi non passa dalle regole di ppe_rules.py."""
    rows = detection_rows(_track_frame(hanging_model, frame, config), hanging_model.names)
    return [{**row, "class_id": HANGING_CLASS_ID, "class_name": HANGING_CLASS} for row in rows]


def selected_classes(config: dict[str, Any]) -> set[str]:
    return set(config.get("classes", [])) | ALWAYS_TRACKED_CLASSES


def encode_frame(frame: Any) -> str:
    """Frame -> JPEG base64. Solo l'immagine inviata viene ridotta: i bbox
    restano nelle coordinate originali (source_size) e il frontend li scala."""
    height, width = frame.shape[:2]
    if width > STREAM_MAX_WIDTH:
        scale = STREAM_MAX_WIDTH / width
        frame = cv2.resize(frame, (STREAM_MAX_WIDTH, round(height * scale)), interpolation=cv2.INTER_AREA)
    ok, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, STREAM_JPEG_QUALITY])
    if not ok:
        raise RuntimeError("Impossibile codificare il frame annotato")
    return base64.b64encode(buffer).decode("ascii")


# ------------------------------------------------------------------
# Sorgenti
# ------------------------------------------------------------------
def _camera_results(model: Any, capture: cv2.VideoCapture, config: dict[str, Any]) -> Iterator[Any]:
    """Legge la webcam frame per frame ed esegue il modello PPE. Tollera
    letture fallite isolate (frequenti con webcam USB); si ferma dopo
    CAMERA_MAX_READ_FAILURES fallimenti di fila (webcam scollegata)."""
    failures = 0
    while True:
        ok, frame = capture.read()
        if not ok or frame is None:
            failures += 1
            if failures >= CAMERA_MAX_READ_FAILURES:
                log("Webcam non risponde (scollegata o occupata): sessione terminata")
                return
            time.sleep(CAMERA_RETRY_DELAY_S)
            continue
        failures = 0
        if CAMERA_MIRROR:
            frame = cv2.flip(frame, 1)
        yield _track_frame(model, frame, config)


def _video_fps(path: str) -> float:
    probe = cv2.VideoCapture(path)
    try:
        return probe.get(cv2.CAP_PROP_FPS) or 30.0
    finally:
        probe.release()


# ------------------------------------------------------------------
# Sessione
# ------------------------------------------------------------------
def run_detection(config: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """Generatore dei messaggi "frame" di una sessione. config viene dalla
    dashboard: source_type ("file" | "camera"), source, classes e parametri
    di inferenza. Va chiuso con close() per rilasciare webcam e video."""
    models = load_models()  # gia' in memoria dall'avvio: nessun ricaricamento
    ppe_model, face_model, hanging_model = models["ppe"], models["face"], models["hanging"]
    for model in models.values():
        reset_tracking(model)
    selected = selected_classes(config)
    # Il modello dei carichi sospesi resta in stand-by se la classe non e' selezionata.
    detect_hanging = HANGING_CLASS in selected

    capture = None
    if config.get("source_type", "file") == "camera":
        camera_id = parse_camera_id(config["source"])
        capture = open_camera(camera_id)
        if not capture.isOpened():
            capture.release()
            raise RuntimeError(camera_open_error(camera_id))
        source_fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
        results = _camera_results(ppe_model, capture, config)
    else:
        source = str(resolve_upload_path(str(config["source"])))
        source_fps = _video_fps(source)
        results = ppe_model.track(
            source=source,
            stream=True,
            vid_stride=max(1, int(config.get("frame_stride", 1))),
            **_track_options(config),
        )

    try:
        for frame_id, result in enumerate(results, start=1):
            frame = result.orig_img
            rows = [row for row in detection_rows(result, ppe_model.names) if row["class_name"] in selected]
            rows.extend(detect_faces(face_model, frame, config))
            rows = filter_dpi_by_person_overlap(rows)
            rows = evaluate_ppe_wearing(rows)
            if detect_hanging:
                rows.extend(detect_hanging_loads(hanging_model, frame, config))
            payload = {
                "type": "frame",
                "frame_id": frame_id,
                "timestamp_s": round((frame_id - 1) / source_fps, 3),
                "detections": rows,
                "source_size": [int(frame.shape[1]), int(frame.shape[0])],
            }
            # include_image=False risparmia banda: il client disegna allora
            # solo i bracket su un canvas trasparente.
            if config.get("include_image", True):
                payload["image"] = encode_frame(frame)
            yield payload
    finally:
        results.close()
        if capture is not None:
            capture.release()
        for model in models.values():
            release_source(model)
