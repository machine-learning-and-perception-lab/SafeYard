"""Video caricati dalla dashboard: salvataggio in uploads/ e validazione dei
percorsi ricevuti dal WebSocket."""
from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from fastapi import UploadFile

from .config import APP_ROOT, UPLOADS_ROOT, VIDEO_EXTENSIONS

UPLOAD_CHUNK_BYTES = 1024 * 1024


async def save_upload(file: UploadFile) -> dict[str, str]:
    """Salva il video con un nome univoco e restituisce {"source", "name"}:
    "source" ("uploads/<nome>") e' cio' che la dashboard rimanda al WebSocket.
    Solleva ValueError se l'estensione non e' tra VIDEO_EXTENSIONS."""
    extension = Path(file.filename or "").suffix.lower()
    if extension not in VIDEO_EXTENSIONS:
        raise ValueError("Formato video non supportato")
    UPLOADS_ROOT.mkdir(exist_ok=True)
    stored_name = f"{uuid4().hex}{extension}"
    with (UPLOADS_ROOT / stored_name).open("wb") as output:
        while chunk := await file.read(UPLOAD_CHUNK_BYTES):
            output.write(chunk)
    return {"source": f"uploads/{stored_name}", "name": file.filename or stored_name}


def resolve_upload_path(value: str) -> Path:
    """'uploads/<nome>' (restituito da /api/upload) -> percorso del file,
    rifiutando qualsiasi percorso fuori da uploads/."""
    candidate = (APP_ROOT / value).resolve()
    if UPLOADS_ROOT.resolve() not in candidate.parents:
        raise ValueError(f"Percorso fuori dalla directory consentita: {value}")
    if not candidate.is_file():
        raise ValueError(f"Video non trovato: {value}. Ricaricalo dalla dashboard.")
    return candidate
