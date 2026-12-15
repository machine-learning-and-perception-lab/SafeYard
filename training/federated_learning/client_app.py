"""Flower ClientApp: ogni client (un PC/cantiere) allena localmente il
modello YOLO sui propri dati per qualche epoca, poi restituisce solo i
pesi aggiornati al server, mai le immagini o le annotazioni.

La configurazione arriva da due fonti:
- variabili d'ambiente FL_* (impostate da run_simulation.py, vedi
  fl_config.load_settings): modello base, batch, ottimizzatore, ...;
- il dizionario `config` inviato dal server ad ogni round: numero del round
  e iperparametri che cambiano round per round (lr, warmup, close_mosaic,
  mu di FedProx).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Optional

import torch
import yaml
from flwr.client import ClientApp, NumPyClient
from flwr.common import Context
from ultralytics.utils.torch_utils import unwrap_model

from fl_config import Settings, load_settings
from fl_model import get_weights, load_model, set_weights, state_dict_to_weights


def _count_images(data_yaml: Path, split_key: str) -> int:
    with open(data_yaml, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    root = Path(config["path"])
    images_dir = root / config[split_key]
    if not images_dir.is_dir():
        return 0
    return sum(1 for _ in images_dir.glob("*.*"))


def _select_device(settings: Settings) -> str:
    """Dentro la simulazione Ray assegna a ogni client una GPU intera e
    imposta CUDA_VISIBLE_DEVICES di conseguenza: il client vede solo la sua
    GPU, che per torch e' sempre la numero 0."""
    if torch.cuda.is_available():
        print(
            f"[FL] Client su GPU: {torch.cuda.get_device_name(0)} "
            f"(CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')})"
        )
        return "0"
    if settings.allow_cpu:
        print("[FL] ATTENZIONE: nessuna GPU visibile, training su CPU (FL_ALLOW_CPU=1).")
        return "cpu"
    raise RuntimeError(
        "Nessuna GPU visibile nel processo client "
        f"(CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r}, PyTorch {torch.__version__}). "
        "Lancia run_simulation.py con --gpus, oppure --allow-cpu se vuoi davvero usare la CPU."
    )


def _snapshot(trainer) -> Dict[str, torch.Tensor]:
    """Copia float32 dei pesi EMA del trainer: sono gli stessi che Ultralytics
    scrive in last.pt/best.pt, ma senza la conversione a fp16 del salvataggio
    su disco (che ad ogni round arrotonderebbe gli aggiornamenti)."""
    return {key: value.detach().cpu().clone() for key, value in unwrap_model(trainer.ema.ema).state_dict().items()}


def _add_proximal_term(model, mu: float) -> None:
    """FedProx: aggiunge alla loss locale (mu/2)*||w - w_globale||^2, che
    trattiene i pesi locali vicino al modello globale ricevuto. Implementato
    come termine aggiunto al gradiente (mu*(w - w_globale)) con hook sui
    parametri, scalato come la loss di Ultralytics: moltiplicata per la batch
    size e, con AMP, per il fattore del GradScaler.

    Gli hook vanno rimossi a fine training: un hook su un parametro che
    riferisce il parametro stesso crea un ciclo che passa per il lato C++ di
    PyTorch e che il garbage collector non vede, quindi il trainer (dataset,
    dataloader, ottimizzatore, ...) restava in memoria ad ogni round fino a
    esaurire la RAM (~5 GB per round per client)."""
    state = {"coeff": 0.0}
    handles = []

    def on_train_start(trainer):
        for param in unwrap_model(trainer.model).parameters():
            if not param.requires_grad:
                continue
            anchor = param.detach().clone()

            def hook(grad, param=param, anchor=anchor):
                return grad + state["coeff"] * (param.detach() - anchor)

            handles.append(param.register_hook(hook))

    def on_train_batch_start(trainer):
        scale = trainer.scaler.get_scale() if trainer.scaler.is_enabled() else 1.0
        state["coeff"] = mu * trainer.batch_size * scale

    def on_train_end(trainer):
        for handle in handles:
            handle.remove()
        handles.clear()

    model.add_callback("on_train_start", on_train_start)
    model.add_callback("on_train_batch_start", on_train_batch_start)
    model.add_callback("on_train_end", on_train_end)


class YoloFlowerClient(NumPyClient):
    """Un client federato = un dataset locale (client_<id>.yaml)."""

    def __init__(self, partition_id: int):
        self.settings = load_settings()
        self.partition_id = partition_id
        self.data_yaml = self.settings.client_yaml(partition_id)
        if not self.data_yaml.is_file():
            raise FileNotFoundError(f"{self.data_yaml} non trovato: esegui prima prepare_data.py")
        self.device = _select_device(self.settings)
        self.model = load_model(self.settings.base_model, model_type=self.settings.model_type, data_yaml=self.data_yaml)

    def get_parameters(self, config):
        return get_weights(self.model)

    def fit(self, parameters, config):
        """Riceve i pesi globali, allena localmente, restituisce i pesi
        aggiornati insieme al numero di esempi usati (per la media pesata)."""
        settings = self.settings
        set_weights(self.model, parameters)
        server_round = int(config["server_round"])
        proximal_mu = float(config.get("proximal_mu", 0.0))
        if proximal_mu > 0:
            _add_proximal_term(self.model, proximal_mu)

        captured: Dict[str, Optional[Dict[str, torch.Tensor]]] = {"best": None, "last": None}
        amp_scale = {"value": 0.0}

        def on_train_start(trainer):
            # Il GradScaler di AMP parte da 65536 e scarta gli step finche' non
            # trova una scala senza overflow (~8 step su questi dati): ripartendo
            # ad ogni round si perderebbe ~1 step su 9. Riprendiamo la scala a
            # cui si era assestato il round precedente (inviata dal server).
            init_scale = float(config.get("amp_init_scale", 0.0))
            if init_scale > 0 and trainer.scaler.is_enabled():
                trainer.scaler._init_scale = init_scale

        def on_model_save(trainer):
            if trainer.best_fitness == trainer.fitness:
                captured["best"] = _snapshot(trainer)

        def on_train_end(trainer):
            captured["last"] = _snapshot(trainer)
            if trainer.scaler.is_enabled():
                amp_scale["value"] = float(trainer.scaler.get_scale())

        self.model.add_callback("on_train_start", on_train_start)
        self.model.add_callback("on_model_save", on_model_save)
        self.model.add_callback("on_train_end", on_train_end)

        self.model.train(
            data=str(self.data_yaml),
            epochs=settings.local_epochs,
            imgsz=settings.imgsz,
            batch=settings.batch,
            device=self.device,
            project=str(settings.client_run_dir / f"client_{self.partition_id}"),
            name=f"round_{server_round}",
            exist_ok=True,
            verbose=False,
            plots=False,
            # con "last" la validazione locale ad ogni epoca non serve (la
            # selezione del modello migliore la fa il server sui modelli
            # globali): Ultralytics valida comunque l'ultima epoca.
            val=settings.client_checkpoint == "best",
            seed=server_round * 100 + self.partition_id,
            fraction=settings.fraction,
            optimizer=settings.optimizer,
            lr0=float(config["lr0"]),
            lrf=float(config["lrf"]),
            momentum=settings.momentum,
            warmup_epochs=float(config["warmup_epochs"]),
            warmup_bias_lr=0.0,
            close_mosaic=int(config["close_mosaic"]),
        )

        state_dict = captured[settings.client_checkpoint] or captured["last"]
        if state_dict is None:
            raise RuntimeError("Il training locale non ha prodotto pesi (callback on_train_end non eseguita).")

        num_examples = round(_count_images(self.data_yaml, "train") * settings.fraction)
        metrics = {"partition_id": self.partition_id, "lr0": float(config["lr0"]), "amp_scale": amp_scale["value"]}
        return state_dict_to_weights(state_dict), num_examples, metrics

    def evaluate(self, parameters, config):
        """Valuta i pesi globali ricevuti sul set di validazione locale."""
        set_weights(self.model, parameters)
        val_metrics = self.model.val(
            data=str(self.data_yaml),
            imgsz=self.settings.imgsz,
            batch=self.settings.batch,
            device=self.device,
            plots=False,
            verbose=False,
            project=str(self.settings.client_run_dir / f"client_{self.partition_id}"),
            name=f"val_round_{config.get('server_round', 0)}",
            exist_ok=True,
        )
        num_examples = _count_images(self.data_yaml, "val")
        map50 = float(val_metrics.box.map50)
        map50_95 = float(val_metrics.box.map)
        # Flower richiede una "loss" scalare: non e' esposta direttamente da
        # model.val(), quindi usiamo 1-mAP50 come proxy (piu' basso = meglio).
        # Le metriche che contano davvero sono nel dizionario metrics.
        return 1.0 - map50, num_examples, {
            "partition_id": self.partition_id,
            "mAP50": map50,
            "mAP50-95": map50_95,
            "fitness": float(val_metrics.fitness),
        }


def client_fn(context: Context):
    # Flower assegna automaticamente partition-id 0..num_supernodes-1
    partition_id = int(context.node_config["partition-id"])
    return YoloFlowerClient(partition_id).to_client()


app = ClientApp(client_fn=client_fn)
