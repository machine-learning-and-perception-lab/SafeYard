"""Flower ServerApp: orchestrazione dei round federati.

Strategie di combinazione (FL_STRATEGY / --strategy in run_simulation.py):
- fedavg : media dei pesi dei client pesata sul numero di immagini.
- fedprox: stessa media di FedAvg, ma ogni client allena con un termine
           prossimale (mu/2)*||w - w_globale||^2 che limita quanto si allontana
           dal modello globale (vedi client_app._add_proximal_term).
- fedavgm: FedAvg con momento lato server: la differenza tra modello globale e
           media dei client viene trattata come un gradiente e applicata con
           momento (server_lr, server_momentum). Il momento si applica solo ai
           parametri allenabili; le statistiche di BatchNorm prendono la media.

Dopo ogni round il server salva il modello globale, raccoglie le metriche di
validazione dei client (media pesata sul numero di immagini di val) e tiene
una copia del modello globale migliore in best_global.pt: e' quello da usare
alla fine, scelto sul val come il best.pt del training centralizzato.
"""
from __future__ import annotations

import json
import shutil
from typing import List, Optional

import numpy as np
from flwr.common import Context, Parameters, ndarrays_to_parameters, parameters_to_ndarrays
from flwr.server import ServerApp, ServerAppComponents, ServerConfig
from flwr.server.strategy import FedAvg

from fl_config import Settings, load_settings, lr_schedule
from fl_model import get_weights, load_model, set_weights, trainable_mask


class FederatedStrategy(FedAvg):
    """FedAvg/FedProx/FedAvgM con salvataggio su disco del modello globale ad
    ogni round, storico delle metriche e selezione del modello migliore."""

    def __init__(self, settings: Settings, **kwargs):
        self.settings = settings
        self.template = load_model(settings.base_model, model_type=settings.model_type, data_yaml=settings.client_yaml(0))
        self.current: List[np.ndarray] = get_weights(self.template)
        self.mask = trainable_mask(self.template)
        self.velocity: Optional[List[np.ndarray]] = None
        self.history: List[dict] = []
        self.best_fitness = -1.0
        self.amp_scale = 0.0  # scala AMP a cui si sono assestati i client (0 = default di PyTorch)
        super().__init__(initial_parameters=ndarrays_to_parameters(self.current), **kwargs)

    def _server_momentum(self, averaged: List[np.ndarray]) -> List[np.ndarray]:
        lr, beta = self.settings.server_lr, self.settings.server_momentum
        if self.velocity is None:
            self.velocity = [np.zeros_like(array, dtype=np.float32) for array in self.current]
        updated = []
        for index, (current, average, is_param) in enumerate(zip(self.current, averaged, self.mask)):
            if not is_param:
                updated.append(average)
                continue
            pseudo_gradient = current - average
            self.velocity[index] = beta * self.velocity[index] + pseudo_gradient
            updated.append((current - lr * self.velocity[index]).astype(current.dtype))
        return updated

    def _global_path(self, server_round: int):
        return self.settings.global_model_dir / f"global_round_{server_round}.pt"

    def aggregate_fit(self, server_round: int, results, failures):
        if failures:
            # Senza questo controllo FedAvg aggregherebbe solo i client
            # sopravvissuti, falsando il confronto tra run.
            raise RuntimeError(f"Round {server_round}: {len(failures)} client falliti: {failures}")
        aggregated_parameters, aggregated_metrics = super().aggregate_fit(server_round, results, failures)
        if aggregated_parameters is None:
            return aggregated_parameters, aggregated_metrics

        client_scales = [float(res.metrics.get("amp_scale", 0.0)) for _, res in results]
        if all(scale > 0 for scale in client_scales):
            self.amp_scale = min(client_scales)

        averaged = parameters_to_ndarrays(aggregated_parameters)
        self.current = self._server_momentum(averaged) if self.settings.strategy == "fedavgm" else averaged

        set_weights(self.template, self.current)
        save_path = self._global_path(server_round)
        self.template.save(str(save_path))
        print(f"[FL] Modello globale del round {server_round} salvato in {save_path}")
        return ndarrays_to_parameters(self.current), aggregated_metrics

    def aggregate_evaluate(self, server_round: int, results, failures):
        loss, metrics = super().aggregate_evaluate(server_round, results, failures)
        if not results:
            return loss, metrics

        total = sum(res.num_examples for _, res in results)
        row = {"round": server_round, **lr_schedule(self.settings, server_round), "amp_scale": self.amp_scale}
        for key in ("mAP50", "mAP50-95", "fitness"):
            row[key] = sum(res.num_examples * float(res.metrics[key]) for _, res in results) / total
        row["per_client"] = {
            int(res.metrics["partition_id"]): {key: float(res.metrics[key]) for key in ("mAP50", "mAP50-95")}
            for _, res in results
        }
        self.history.append(row)

        if row["fitness"] > self.best_fitness:
            self.best_fitness = row["fitness"]
            best_path = self.settings.global_model_dir / "best_global.pt"
            shutil.copyfile(self._global_path(server_round), best_path)
            print(f"[FL] Nuovo modello globale migliore: round {server_round} (fitness={row['fitness']:.4f})")

        print(
            f"[FL] Round {server_round} | val federata: mAP50={row['mAP50']:.4f} "
            f"mAP50-95={row['mAP50-95']:.4f} | migliore finora: {self.best_fitness:.4f}"
        )
        with open(self.settings.run_dir / "history.json", "w", encoding="utf-8") as handle:
            json.dump({"best_fitness": self.best_fitness, "rounds": self.history}, handle, indent=2)
        return loss, {**metrics, "mAP50": row["mAP50"], "mAP50-95": row["mAP50-95"]}


def server_fn(context: Context) -> ServerAppComponents:
    settings = load_settings()
    settings.global_model_dir.mkdir(parents=True, exist_ok=True)
    with open(settings.run_dir / "run_config.json", "w", encoding="utf-8") as handle:
        json.dump(settings.as_dict(), handle, indent=2)

    def fit_config(server_round: int) -> dict:
        proximal_mu = settings.proximal_mu if settings.strategy == "fedprox" else 0.0
        return {
            "server_round": server_round,
            "proximal_mu": proximal_mu,
            "amp_init_scale": strategy.amp_scale,
            **lr_schedule(settings, server_round),
        }

    # Con un val condiviso (shared, shared-val) tutti i client valuterebbero il
    # modello globale sullo stesso set ottenendo gli stessi numeri: basta che
    # lo faccia un client per round.
    evaluate_clients = 1 if settings.shared_val else settings.num_clients
    strategy = FederatedStrategy(
        settings,
        fraction_fit=1.0,
        fraction_evaluate=evaluate_clients / settings.num_clients,
        min_fit_clients=settings.num_clients,
        min_evaluate_clients=evaluate_clients,
        min_available_clients=settings.num_clients,
        on_fit_config_fn=fit_config,
        on_evaluate_config_fn=lambda server_round: {"server_round": server_round},
    )
    return ServerAppComponents(strategy=strategy, config=ServerConfig(num_rounds=settings.num_rounds))


app = ServerApp(server_fn=server_fn)
