"""Configurazione di un run federato, condivisa da client, server e script.

Tutti i parametri del run sono letti da variabili d'ambiente FL_* (vedi
load_settings). run_simulation.py le imposta a partire dai suoi argomenti da
riga di comando PRIMA di avviare Ray, cosi' i processi client (che ereditano
l'ambiente del processo principale) vedono la stessa configurazione del server.

Contiene anche lr_schedule(), che ricostruisce round per round lo schedule
del training centralizzato.

Modulo senza dipendenze pesanti (niente torch/ultralytics): importabile anche
dagli script di sola preparazione dei dati.
"""
from __future__ import annotations

import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List

FL_ROOT = Path(__file__).resolve().parent


STRATEGIES = ("fedavg", "fedprox", "fedavgm")


CLIENT_CHECKPOINTS = ("last", "best")
# Come vengono assegnati i dati di federated_data/ ai client:
# - split      : ogni client ha il proprio train e il proprio val (setup a silos);
# - shared     : tutti i client allenano su tutto il train e validano su tutto il val;
# - shared-val : train diviso come in split, val unico (unione dei val dei client);
# - noniid     : train diviso per FONTE delle immagini (tutte le immagini di una
#                fonte a un solo client, proporzioni da --split-ratio), val unico
#                come in shared-val.
DATA_MODES = ("split", "shared", "shared-val", "noniid")


@dataclass(frozen=True)
class Settings:
    """Parametri di un run federato. I default replicano il training
    centralizzato del modello PPE usato dall'applicativo (models/ppe.pt,
    configurazione in training/ppe/runs/yoloworld_finetuned/args.yaml):
    YOLO-World v8m, 100 epoche totali, MuSGD lr0=0.01 lrf=0.01, warmup
    3 epoche, close_mosaic 10."""

    run_name: str
    strategy: str
    client_checkpoint: str
    base_model: Path
    model_type: str
    data_dir: Path
    data_mode: str
    split_ratio: str
    num_clients: int
    num_rounds: int
    local_epochs: int
    batch: int
    imgsz: int
    optimizer: str
    lr0: float
    lrf: float
    momentum: float
    warmup_epochs: float
    close_mosaic: int
    proximal_mu: float
    server_lr: float
    server_momentum: float
    fraction: float
    allow_cpu: bool

    @property
    def run_dir(self) -> Path:
        return FL_ROOT / "runs" / self.run_name

    @property
    def global_model_dir(self) -> Path:
        return self.run_dir / "global_model"

    @property
    def client_run_dir(self) -> Path:
        return self.run_dir / "client"

    @property
    def shared_val(self) -> bool:
        """True se tutti i client validano sullo stesso set."""
        return self.data_mode != "split"

    def client_yaml(self, partition_id: int) -> Path:
        if self.data_mode == "split":
            return self.data_dir / f"client_{partition_id}.yaml"
        # YAML generati da write_client_yamls nella cartella del run
        return self.run_dir / "data" / f"client_{partition_id}.yaml"

    def as_dict(self) -> dict:
        return {key: str(value) if isinstance(value, Path) else value for key, value in asdict(self).items()}


def _env(name: str, default: str) -> str:
    value = os.environ.get(name)
    return default if value is None or value == "" else value


def _resolve(path: str) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else (FL_ROOT / candidate).resolve()


def parse_split_ratio(text: str, num_clients: int) -> List[float]:
    """"50/50", "80/20", "0.8,0.2" -> frazioni normalizzate, una per client
    (nell'ordine client_0, client_1, ...). Vuoto = parti uguali."""
    if not text:
        return [1.0 / num_clients] * num_clients
    values = [float(value) for value in re.split(r"[/,:]", text) if value.strip()]
    if len(values) != num_clients or any(value <= 0 for value in values):
        raise ValueError(f"--split-ratio {text!r}: servono {num_clients} valori positivi, es. 50/50 o 80/20")
    return [value / sum(values) for value in values]


def default_run_name(strategy: str, data_mode: str, split_ratio: str = "") -> str:
    if data_mode == "split":
        return strategy
    name = f"{strategy}_{data_mode.replace('-', '')}"
    if data_mode == "noniid" and split_ratio:
        name += "_" + "-".join(re.split(r"[/,:]", split_ratio))
    return name


def load_settings() -> Settings:
    strategy = _env("FL_STRATEGY", "fedavg").lower()
    if strategy not in STRATEGIES:
        raise ValueError(f"FL_STRATEGY={strategy!r} non valida: usa una tra {STRATEGIES}")
    client_checkpoint = _env("FL_CLIENT_CHECKPOINT", "last").lower()
    if client_checkpoint not in CLIENT_CHECKPOINTS:
        raise ValueError(f"FL_CLIENT_CHECKPOINT={client_checkpoint!r} non valido: usa una tra {CLIENT_CHECKPOINTS}")
    data_mode = _env("FL_DATA_MODE", "split").lower()
    if data_mode not in DATA_MODES:
        raise ValueError(f"FL_DATA_MODE={data_mode!r} non valida: usa una tra {DATA_MODES}")
    split_ratio = _env("FL_SPLIT_RATIO", "")
    num_clients = int(_env("FL_NUM_CLIENTS", "2"))
    if split_ratio and data_mode != "noniid":
        raise ValueError("FL_SPLIT_RATIO / --split-ratio si usa solo con la modalita' noniid")
    parse_split_ratio(split_ratio, num_clients)  # validazione

    return Settings(
        run_name=_env("FL_RUN_NAME", default_run_name(strategy, data_mode, split_ratio)),
        strategy=strategy,
        client_checkpoint=client_checkpoint,
        base_model=_resolve(_env("FL_BASE_MODEL", "base_models/yolov8m-worldv2.pt")),
        model_type=_env("FL_MODEL_TYPE", "auto").lower(),
        data_dir=_resolve(_env("FL_DATA_DIR", "federated_data")),
        data_mode=data_mode,
        split_ratio=split_ratio,
        num_clients=num_clients,
        num_rounds=int(_env("FL_ROUNDS", "20")),
        local_epochs=int(_env("FL_LOCAL_EPOCHS", "5")),
        batch=int(_env("FL_BATCH_SIZE", "16")),
        imgsz=int(_env("FL_IMGSZ", "640")),
        optimizer=_env("FL_OPTIMIZER", "MuSGD"),
        lr0=float(_env("FL_LR0", "0.01")),
        lrf=float(_env("FL_LRF", "0.01")),
        momentum=float(_env("FL_MOMENTUM", "0.937")),
        warmup_epochs=float(_env("FL_WARMUP_EPOCHS", "3")),
        close_mosaic=int(_env("FL_CLOSE_MOSAIC", "10")),
        proximal_mu=float(_env("FL_PROXIMAL_MU", "0.01")),
        server_lr=float(_env("FL_SERVER_LR", "1.0")),
        server_momentum=float(_env("FL_SERVER_MOMENTUM", "0.9")),
        fraction=float(_env("FL_FRACTION", "1.0")),
        allow_cpu=_env("FL_ALLOW_CPU", "0") == "1",
    )


def lr_schedule(settings: Settings, server_round: int) -> Dict[str, float]:
    """Iperparametri di training locale per un round, scelti in modo che la
    sequenza dei round riproduca lo schedule del training centralizzato su
    num_rounds * local_epochs epoche totali:

    - learning rate: lo scheduler lineare di Ultralytics e' lr0*lf(e) con
      lf(e) = (1 - e/E)*(1 - lrf) + lrf. Ogni round riparte da zero, quindi
      gli passiamo lr0 e lrf "locali" tali che il tratto lineare del round
      coincida con il tratto [start, start + local_epochs] dello schedule
      globale;
    - warmup solo nel primo round;
    - close_mosaic: mosaic disattivato nelle ultime close_mosaic epoche
      GLOBALI (con 5 epoche locali e close_mosaic=10, gli ultimi 2 round).
    """
    total_epochs = settings.num_rounds * settings.local_epochs
    start = (server_round - 1) * settings.local_epochs
    end = start + settings.local_epochs

    def lf(epoch: int) -> float:
        return max(1 - epoch / total_epochs, 0) * (1.0 - settings.lrf) + settings.lrf

    close_mosaic = min(max(end - (total_epochs - settings.close_mosaic), 0), settings.local_epochs)
    return {
        "lr0": settings.lr0 * lf(start),
        "lrf": lf(end) / lf(start),
        "warmup_epochs": settings.warmup_epochs if server_round == 1 else 0.0,
        "close_mosaic": int(close_mosaic),
    }
