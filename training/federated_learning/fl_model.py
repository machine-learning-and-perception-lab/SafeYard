"""Modello YOLO nel training federato: caricamento dei checkpoint e
conversione dei pesi da/verso il formato scambiato da Flower.

Tipo di checkpoint: per il TRAINING serve la classe giusta: un checkpoint
YOLO-World richiede YOLOWorld (altrimenti "C2fAttn.forward() missing ...
'guide'"), un checkpoint YOLO "normale" caricato con YOLOWorld fallisce con
"KeyError: 'yaml_file'". load_model() auto-rileva il tipo, ma puoi forzarlo
con FL_MODEL_TYPE=world|standard.

Conversione pesi: Flower aggrega liste di np.ndarray; get_weights/set_weights
convertono lo state_dict del modello Ultralytics da/verso quel formato, con le
chiavi ordinate alfabeticamente cosi' che client e server usino lo stesso
ordine.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np
import torch
from ultralytics import YOLO, YOLOWorld
from ultralytics.nn.tasks import DetectionModel, WorldModel

from fl_data import read_class_names

ModelType = Union[YOLO, YOLOWorld]


def _align_parameter_shapes(model: torch.nn.Module) -> None:
    """Checkpoint salvati con versioni diverse di Ultralytics possono avere lo
    stesso parametro con shape diverse ma stesso numero di elementi (es. il
    bias di BNContrastiveHead: () in yolov8m-worldv2.pt, (1,) nei modelli
    allenati con 8.4.x). Il trainer scarterebbe in silenzio quei pesi
    (intersect_dicts confronta le shape), quindi li riallineiamo alla shape
    che costruisce la versione installata."""
    reference = type(model)(model.yaml, nc=model.yaml.get("nc"), verbose=False).state_dict()
    for name, param in list(model.named_parameters()):
        target = reference.get(name)
        if target is None or param.shape == target.shape or param.numel() != target.numel():
            continue
        module_name, _, attr = name.rpartition(".")
        module = model.get_submodule(module_name) if module_name else model
        setattr(module, attr, torch.nn.Parameter(param.detach().reshape(target.shape), requires_grad=param.requires_grad))


def load_model(
    weights_path: Union[str, Path],
    model_type: Optional[str] = None,
    data_yaml: Optional[Union[str, Path]] = None,
) -> ModelType:
    """Carica un checkpoint YOLO (.pt).

    model_type:
        - "world"    -> forza la classe YOLOWorld (per checkpoint YOLO-World)
        - "standard" -> forza la classe YOLO generica (YOLOv8/v11 "normali")
        - "auto" / None -> auto-rileva il tipo dal checkpoint (default)

    Se data_yaml e' passato, il modello viene adattato alle classi del dataset:
    per YOLO-World si calcolano gli embedding testuali CLIP delle classi
    (set_classes), per YOLO standard si ricostruisce la testa con il nuovo nc.
    """
    resolved = (model_type or os.environ.get("FL_MODEL_TYPE", "auto")).lower()

    if resolved == "world":
        model = YOLOWorld(str(weights_path))
    elif resolved == "standard":
        model = YOLO(str(weights_path))
    elif resolved != "auto":
        raise ValueError(f"FL_MODEL_TYPE/model_type non valido: {resolved!r} (usa 'world', 'standard' o 'auto')")
    else:
        # auto-detect: prova prima con la classe generica, e passa a YOLOWorld
        # solo se il checkpoint e' davvero un modello world.
        model = YOLO(str(weights_path))
        if isinstance(model.model, WorldModel):
            model = YOLOWorld(str(weights_path))

    if isinstance(model.model, WorldModel):
        _align_parameter_shapes(model.model)

    if data_yaml is not None:
        names = read_class_names(data_yaml)
        if isinstance(model.model, WorldModel):
            if list(model.names.values()) != names:
                # cache_clip_model=False: altrimenti il modello CLIP resta
                # attaccato come sottomodulo e finisce nello state_dict
                # (834 tensori invece di 532), rompendo lo scambio dei pesi.
                model.model.set_classes(names, cache_clip_model=False)
                model.model.names = {index: name for index, name in enumerate(names)}
        elif isinstance(model.model, DetectionModel):
            if model.model.model[-1].nc != len(names):
                pretrained_model = model.model
                model.model = DetectionModel(pretrained_model.yaml, nc=len(names), verbose=False)
                model.model.load(pretrained_model, verbose=False)
            model.model.names = {index: name for index, name in enumerate(names)}
        else:
            raise ValueError("L'adattamento automatico delle classi supporta solo checkpoint YOLO detection.")

    return model


def state_dict_to_weights(state_dict: Dict[str, torch.Tensor]) -> List[np.ndarray]:
    """Converte uno state_dict in lista di ndarray (chiavi ordinate)."""
    return [state_dict[key].detach().cpu().numpy() for key in sorted(state_dict.keys())]


def get_weights(model: ModelType) -> List[np.ndarray]:
    """Estrae lo state_dict del modello sottostante come lista di ndarray,
    in un ordine deterministico (chiavi ordinate alfabeticamente) cosi' che
    client diversi restituiscano array nello stesso ordine."""
    return state_dict_to_weights(model.model.state_dict())


def set_weights(model: ModelType, parameters: List[np.ndarray]) -> None:
    """Ricarica nel modello una lista di ndarray prodotta da get_weights
    (stesso ordine di chiavi), preservando dtype e shape originali di ogni
    tensore (alcuni buffer come num_batches_tracked sono interi)."""
    state_dict = model.model.state_dict()
    keys = sorted(state_dict.keys())
    if len(keys) != len(parameters):
        raise ValueError(
            f"Numero di tensori non corrispondente: modello={len(keys)}, ricevuti={len(parameters)}. "
            "Client e server devono usare lo stesso checkpoint di partenza (stessa architettura)."
        )
    new_state_dict = {
        key: torch.tensor(array, dtype=state_dict[key].dtype).reshape(state_dict[key].shape)
        for key, array in zip(keys, parameters)
    }
    model.model.load_state_dict(new_state_dict, strict=True)


def trainable_mask(model: ModelType) -> List[bool]:
    """Per ogni elemento di get_weights(model): True se e' un parametro
    allenabile, False se e' un buffer (running_mean/var di BatchNorm,
    num_batches_tracked, ...). Serve alle strategie server con momento, che
    non devono applicare il momento alle statistiche di BatchNorm."""
    parameter_names = {name for name, _ in model.model.named_parameters()}
    return [key in parameter_names for key in sorted(model.model.state_dict().keys())]
