"""Invio dei frame sul WebSocket di rilevamento.

- acquire_detection_slot: i modelli sono condivisi, quindi un solo
  rilevamento alla volta per backend;
- stream_frames: l'inferenza gira in un thread, l'invio nell'event loop, con
  uno slot "ultimo frame" che scarta i frame vecchi se il client e' lento.
"""
from __future__ import annotations

import asyncio
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from fastapi import WebSocket


async def acquire_detection_slot(lock: asyncio.Lock, timeout_s: float) -> bool:
    """Attende (poco) che si liberi lo slot: dopo uno Stop/Start rapido la
    sessione precedente puo' impiegare un frame ad accorgersi della chiusura."""
    deadline = time.monotonic() + timeout_s
    while lock.locked():
        if time.monotonic() >= deadline:
            return False
        await asyncio.sleep(0.1)
    await lock.acquire()  # lock libero: nessuna sospensione, quindi nessuna corsa
    return True


_END = object()


async def stream_frames(
    websocket: WebSocket,
    loop: asyncio.AbstractEventLoop,
    executor: ThreadPoolExecutor,
    frames: Any,
) -> None:
    """Produttore (inferenza nel thread) e consumatore (invio) separati, con
    uno slot "ultimo frame": se il client e' piu' lento dell'inferenza i frame
    vecchi vengono scartati invece di accumularsi. Cosi' il ritardo resta
    costante e il buffer di scrittura del WebSocket non si satura."""
    latest: asyncio.Queue = asyncio.Queue(maxsize=1)

    def put_latest(item: Any) -> None:
        if latest.full():
            latest.get_nowait()  # scarta il frame non ancora inviato
        latest.put_nowait(item)

    async def producer() -> None:
        try:
            while True:
                payload = await loop.run_in_executor(executor, next, frames, _END)
                put_latest(payload)
                if payload is _END:
                    return
        except Exception as exc:
            put_latest(exc)

    producer_task = asyncio.create_task(producer())
    try:
        while True:
            item = await latest.get()
            if item is _END:
                return
            if isinstance(item, Exception):
                raise item
            await websocket.send_json(item)
    finally:
        producer_task.cancel()
