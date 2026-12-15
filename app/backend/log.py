"""Messaggi del backend su console, con prefisso [DPI] (vedi README, Diagnostica)."""


def log(message: str) -> None:
    print(f"[DPI] {message}", flush=True)
