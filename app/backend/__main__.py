"""Avvio del backend con `python -m backend` (dalla cartella app/).

Equivale a:
    python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000 --ws websockets-sansio
"""
import argparse

import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(description="Avvia il backend SafeYard.")
    parser.add_argument("--host", default="0.0.0.0", help="indirizzo di ascolto (default: tutte le interfacce)")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    # "websockets-sansio": con l'implementazione WebSocket di default il
    # keepalive va in errore (AssertionError) quando ping e invio dei frame
    # attendono insieme lo svuotamento del buffer.
    uvicorn.run("backend.main:app", host=args.host, port=args.port, ws="websockets-sansio", log_level="info")


if __name__ == "__main__":
    main()
