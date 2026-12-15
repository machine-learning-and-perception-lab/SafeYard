"""Webcam collegate al PC del backend: ricerca, apertura e validazione degli id.

Funziona su Windows, macOS e Linux, usando per ciascun sistema il backend di
cattura nativo di OpenCV:

    Windows  DirectShow, poi Media Foundation   webcam cercate per indice (0, 1, ...)
    macOS    AVFoundation                       webcam cercate per indice (0, 1, ...)
    Linux    Video4Linux2                       webcam cercate tra i /dev/video*

Una webcam viene elencata solo se si apre E restituisce un frame: cosi' non
compaiono i nodi che non producono immagini (su Linux ogni webcam USB crea di
solito anche un nodo di metadati) ne' dispositivi occupati o non autorizzati.

L'id di una webcam e' l'indice (int) o il percorso /dev/videoN (str) restituito
da /api/devices: il WebSocket accetta solo id di questa forma (parse_camera_id),
mai indirizzi arbitrari.
"""
from __future__ import annotations

import re
import sys
import threading
from pathlib import Path
from typing import Any, Union

import cv2

from .config import CAMERA_MAX_CONSECUTIVE_MISSES, CAMERA_MAX_INDEX, CAMERA_PROBE_READS
from .log import log

CameraId = Union[int, str]

# La ricerca prova anche indici/dispositivi inesistenti: senza questo, OpenCV
# riempirebbe la console di avvisi [WARN] per ogni tentativo fallito.
cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)

CAMERA_ID_PATTERN = re.compile(r"^(\d{1,2}|/dev/video\d+)$")
IS_WINDOWS = sys.platform == "win32"
IS_MACOS = sys.platform == "darwin"
IS_LINUX = sys.platform.startswith("linux")


def _capture_apis() -> list[int]:
    """Backend di cattura OpenCV da provare, in ordine di preferenza."""
    if IS_WINDOWS:
        apis = [cv2.CAP_DSHOW, cv2.CAP_MSMF]
    elif IS_MACOS:
        apis = [cv2.CAP_AVFOUNDATION]
    elif IS_LINUX:
        apis = [cv2.CAP_V4L2]
    else:
        apis = []
    return apis + [cv2.CAP_ANY]


def open_camera(camera_id: CameraId) -> cv2.VideoCapture:
    """Apre la webcam con il primo backend di cattura che funziona. Il
    risultato va controllato con isOpened()."""
    capture = cv2.VideoCapture()
    for api in _capture_apis():
        capture = cv2.VideoCapture(camera_id, api)
        if capture.isOpened():
            return capture
        capture.release()
    return capture


def parse_camera_id(value: Any) -> CameraId:
    """Valida un id ricevuto dalla dashboard: '0' -> 0, '/dev/video2' ->
    '/dev/video2'. Qualsiasi altro valore solleva ValueError."""
    text = str(value).strip()
    if not CAMERA_ID_PATTERN.match(text):
        raise ValueError(f"Webcam non valida: {value!r}")
    return int(text) if text.isdigit() else text


def _linux_candidates() -> list[str]:
    """I /dev/videoN, ordinati per numero (video2 prima di video10)."""
    devices = [path for path in Path("/dev").glob("video*") if path.name[5:].isdigit()]
    return [str(path) for path in sorted(devices, key=lambda path: int(path.name[5:]))]


def _linux_device_name(device: str) -> str:
    """Nome del dispositivo dichiarato dal driver (es. "HD Pro Webcam C920")."""
    try:
        return (Path("/sys/class/video4linux") / Path(device).name / "name").read_text().strip()
    except OSError:
        return ""


def _delivers_frames(capture: cv2.VideoCapture) -> bool:
    """True se la webcam restituisce un frame. Si tentano alcune letture:
    alcune webcam (es. su macOS) scartano i primi frame appena aperte."""
    for _ in range(CAMERA_PROBE_READS):
        ok, frame = capture.read()
        if ok and frame is not None and frame.size:
            return True
    return False


def scan_cameras() -> list[dict[str, Any]]:
    """Prova ad aprire le webcam del PC di questo backend e restituisce quelle
    utilizzabili: [{"id", "name", "width", "height"}, ...]."""
    by_index = not IS_LINUX
    candidates: list[CameraId] = list(range(CAMERA_MAX_INDEX)) if by_index else _linux_candidates()

    cameras: list[dict[str, Any]] = []
    misses = 0
    for candidate in candidates:
        capture = open_camera(candidate)
        try:
            usable = capture.isOpened() and _delivers_frames(capture)
            width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)) if usable else 0
            height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) if usable else 0
        finally:
            capture.release()

        if not usable:
            misses += 1
            if by_index and misses >= CAMERA_MAX_CONSECUTIVE_MISSES:
                break
            continue
        misses = 0
        label = (_linux_device_name(candidate) if IS_LINUX else "") or f"Webcam {len(cameras) + 1}"
        cameras.append({
            "id": candidate,
            "name": label + (f" ({width}x{height})" if width and height else ""),
            "width": width,
            "height": height,
        })

    if not cameras:
        if IS_MACOS:
            log("Nessuna webcam trovata: su macOS verifica il permesso Videocamera per il terminale "
                "(Impostazioni di Sistema > Privacy e sicurezza > Videocamera).")
        elif IS_LINUX:
            log("Nessuna webcam trovata: verifica /dev/video* e che l'utente sia nel gruppo 'video'.")
    return cameras


def request_camera_permission() -> None:
    """macOS: OpenCV puo' chiedere il permesso Videocamera solo dal thread
    principale, mentre la ricerca delle webcam gira nei thread del server.
    Va quindi chiamata una volta all'avvio (lifespan, thread principale):
    al primo avvio macOS mostra la richiesta di permesso e l'avvio attende la
    risposta; negli avvii successivi il permesso e' gia' registrato. Su
    Windows e Linux non serve e non fa nulla."""
    if not IS_MACOS:
        return
    log("Controllo del permesso Videocamera (macOS)...")
    capture = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)
    capture.release()


_camera_cache: list[dict[str, Any]] = []
_camera_scan_lock = threading.Lock()


def available_cameras(busy: bool) -> list[dict[str, Any]]:
    """Webcam rilevate ora sul PC di questo backend.

    Durante un rilevamento (busy=True) la webcam in uso e' occupata e non si
    puo' riaprire: in quel caso si restituisce l'ultima scansione."""
    with _camera_scan_lock:
        if busy:
            return list(_camera_cache)
        _camera_cache[:] = scan_cameras()
        return list(_camera_cache)


def camera_open_error(camera_id: CameraId) -> str:
    """Messaggio d'errore, specifico per sistema, quando una webcam non si apre."""
    message = f"Impossibile aprire la webcam {camera_id}."
    if IS_MACOS:
        return message + " Verifica il permesso Videocamera per il terminale che esegue il backend."
    if IS_LINUX:
        return message + " Verifica /dev/video*, i permessi del gruppo 'video' e, su WSL, il collegamento USB."
    return message + " Verifica che sia collegata e non usata da un'altra applicazione."
