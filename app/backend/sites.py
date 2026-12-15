"""Elenco dei cantieri: un cantiere = un backend = una sezione di backends.ini."""
from __future__ import annotations

import configparser

from .config import BACKENDS_FILE
from .log import log


def load_backends() -> list[dict[str, str]]:
    """Legge backends.ini. Il file viene riletto a ogni richiesta: cambiare un
    IP li' non richiede di riavviare il backend. Senza file -> lista vuota
    (la dashboard usa solo il backend da cui e' stata aperta).

    Solleva configparser.Error se il file non e' un INI valido."""
    if not BACKENDS_FILE.is_file():
        return []
    parser = configparser.ConfigParser(interpolation=None)
    parser.read(BACKENDS_FILE, encoding="utf-8")
    backends = []
    for section in parser.sections():
        url = parser[section].get("url", "").strip().rstrip("/")
        if not url.startswith(("http://", "https://")):
            log(f"backends.ini: sezione [{section}] ignorata (url mancante o non valido)")
            continue
        backends.append({
            "id": section,
            "name": parser[section].get("name", "").strip(),
            "url": url,
        })
    return backends
