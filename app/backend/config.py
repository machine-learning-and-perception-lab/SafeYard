"""Configurazione del backend: percorsi, modelli, classi e soglie.

E' il punto da modificare per cambiare un modello, una classe o una soglia,
senza toccare la logica degli altri moduli.
"""
from __future__ import annotations

from pathlib import Path

# ------------------------------------------------------------------
# Percorsi
# ------------------------------------------------------------------
APP_ROOT = Path(__file__).resolve().parent.parent          # app/
STATIC_ROOT = APP_ROOT / "static"                          # dashboard web
UPLOADS_ROOT = APP_ROOT / "uploads"                        # video caricati
BACKENDS_FILE = APP_ROOT / "backends.ini"                  # elenco dei cantieri
# Pesi dei modelli: cartella models/ nella radice del repository, unica
# copia condivisa con il codice di training (training/*).
MODELS_ROOT = APP_ROOT.parent / "models"

# ------------------------------------------------------------------
# Modelli
# ------------------------------------------------------------------
PPE_MODEL_PATH = MODELS_ROOT / "ppe.pt"                    # YOLO-World FT: person, helmet, vest
FACE_MODEL_PATH = MODELS_ROOT / "face.pt"                  # YOLOv8l-face
# Modello dedicato ai carichi sospesi (YOLO-World v2 fine-tuned su HangCon,
# classe singola). Caricato all'avvio come gli altri, usato solo se la
# classe HANGING_CLASS e' selezionata nella dashboard.
HANGING_MODEL_PATH = MODELS_ROOT / "hanging_loads.pt"

# Parametri di inferenza di default (la dashboard puo' inviarne altri).
DEFAULT_TRACKER = "bytetrack.yaml"
DEFAULT_IMGSZ = 640
DEFAULT_CONF = 0.25
DEFAULT_IOU = 0.7

# ------------------------------------------------------------------
# Classi: nomi dei modelli -> nomi mostrati nella dashboard. Gli id e i
# nomi devono corrispondere a DETECTION_CLASSES in static/js/config.js.
# ------------------------------------------------------------------
CLASS_LABELS = {
    "helmet": "casco",
    "vest": "gilet",
    "glove": "guanti",
    "gloves": "guanti",
    "person": "persona",
    "face": "volto",
}
FACE_CLASS_ID = 4
HANGING_CLASS_ID = 5
HANGING_CLASS = "carico_sospeso"
ALWAYS_TRACKED_CLASSES = {"persona", "volto"}      # rilevate sempre, non disattivabili
PPE_CLASSES = {"casco", "gilet", "guanti"}          # soggette alle regole di ppe_rules.py

# ------------------------------------------------------------------
# Regole sui DPI (vedi ppe_rules.py)
# ------------------------------------------------------------------
PPE_PERSON_OVERLAP_THRESHOLD = 0.75   # quota del bbox DPI che deve stare dentro una persona
FACE_PERSON_OVERLAP_THRESHOLD = 0.5   # quota del bbox volto che deve stare dentro la persona
VEST_BODY_OVERLAP_THRESHOLD = 0.5     # quota del bbox gilet nella zona centrale del corpo

# ------------------------------------------------------------------
# Webcam (vedi cameras.py)
# ------------------------------------------------------------------
CAMERA_MAX_INDEX = 10                 # Windows/macOS: indici provati 0..9
CAMERA_MAX_CONSECUTIVE_MISSES = 3     # ...fermandosi dopo 3 indici di fila non apribili
CAMERA_PROBE_READS = 5                # letture tentate per confermare che una webcam funziona
CAMERA_MAX_READ_FAILURES = 30         # letture fallite di fila prima di chiudere la sessione live
# Specchia orizzontalmente i frame delle webcam (effetto "specchio", utile con
# la webcam frontale di un portatile). Per telecamere fisse di cantiere: False.
CAMERA_MIRROR = True

# ------------------------------------------------------------------
# Upload, streaming e sessioni
# ------------------------------------------------------------------
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
STREAM_MAX_WIDTH = 1280               # i frame inviati al browser vengono rimpiccioliti oltre questa larghezza
STREAM_JPEG_QUALITY = 80
# Secondi di attesa che si liberi lo slot di rilevamento (Stop/Start rapido).
DETECTION_LOCK_TIMEOUT_S = 5.0
