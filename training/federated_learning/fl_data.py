"""Dati dei client federati: lettura dei dataset YOLO e preparazione dei
dati di ogni client per le modalita' shared, shared-val e noniid
(write_client_yamls), incluso lo split non-IID per fonte delle immagini
(SOURCE_RULES, partition_by_source).

Modulo senza dipendenze pesanti (niente torch/ultralytics).
"""
from __future__ import annotations

import itertools
import json
import re
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Union

import yaml

from fl_config import Settings, parse_split_ratio

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def read_class_names(data_yaml: Union[str, Path]) -> List[str]:
    with open(data_yaml, "r", encoding="utf-8") as handle:
        dataset = yaml.safe_load(handle)
    raw_names = dataset.get("names")
    if isinstance(raw_names, dict):
        names = [str(raw_names[index]) for index in range(len(raw_names))]
    elif isinstance(raw_names, list):
        names = [str(name) for name in raw_names]
    else:
        raise ValueError(f"Il dataset YAML {data_yaml} deve definire 'names' come lista o dizionario indicizzato.")
    if not names:
        raise ValueError(f"Il dataset YAML {data_yaml} non definisce alcuna classe.")
    return names


def _images_in(directories: List[Path]) -> List[Path]:
    """Immagini delle cartelle client_<id>/images/<split> di prepare_data.py,
    cartella per cartella e in ordine alfabetico."""
    return [
        image for directory in directories for image in sorted(directory.iterdir())
        if image.suffix.lower() in IMAGE_EXTENSIONS
    ]


def _label_of(image: Path) -> Path:
    """client_<id>/images/<split>/x.jpg -> client_<id>/labels/<split>/x.txt"""
    return image.parent.parent.parent / "labels" / image.parent.name / f"{image.stem}.txt"


def _link_split(destination: Path, images: List[Path]) -> None:
    """Crea destination/images e destination/labels con un link simbolico per
    ogni immagine e la sua etichetta: nessuna copia dei dati."""
    images_out, labels_out = destination / "images", destination / "labels"
    if destination.exists():
        shutil.rmtree(destination)
    images_out.mkdir(parents=True)
    labels_out.mkdir(parents=True)
    for image in images:
        (images_out / image.name).symlink_to(image.resolve())
        label = _label_of(image)
        if label.is_file():
            (labels_out / label.name).symlink_to(label.resolve())


# Fonti delle immagini del train PPE, riconosciute dal nome del file (il
# dataset unisce immagini di provenienze diverse, esportate da Roboflow come
# "<nome originale>_jpg.rf.<hash>.jpg"). Ogni fonte e' un dominio a se'
# (telecamere, inquadrature, scene, proporzioni di classi diverse), quindi in
# modalita' noniid finisce interamente a un solo client. Le immagini che non
# corrispondono a nessuna regola formano la fonte "misc" (foto web sparse).
SOURCE_RULES = (
    ("ppe", r"^ppe_\d+$"),                       # dataset PPE pubblico
    ("video", r"^Video\d+_\d+$"),               # frame di videocamera
    ("image", r"^image_\d+$"),
    ("coco", r"^\d{12}$"),                       # immagini COCO (scene generiche)
    ("webcam", r"^(WIN_)?20220621_"),            # webcam/telefono, stessa sessione
    ("kakaotalk", r"^KakaoTalk_"),               # foto da chat
    ("boots", r"^boots\d+$"),
    ("numwords", r"^(Aitin|Photin|Tan|Twalv|Nein|Aight[A-Za-z]*|Tsirin[A-Za-z]*|Thavantin[A-Za-z]*)\d+$"),
)


def source_of(image_name: str) -> str:
    """Fonte di un'immagine dal nome del file (vedi SOURCE_RULES)."""
    stem = re.sub(r"\.rf\.[0-9a-f]+", "", image_name)
    stem = re.sub(r"\.(jpe?g|png|bmp|webp)$", "", stem, flags=re.IGNORECASE)
    stem = re.sub(r"_(jpe?g|png)$", "", stem, flags=re.IGNORECASE)
    for source, pattern in SOURCE_RULES:
        if re.match(pattern, stem):
            return source
    return "misc"


def partition_by_source(images: List[Path], ratios: List[float]) -> List[List[str]]:
    """Assegna ogni fonte (intera) a un client, scegliendo fra tutte le
    assegnazioni possibili quella con numero di immagini per client piu' vicino
    a ratios. Le fonti sono indivisibili, quindi le proporzioni ottenute sono
    approssimate. Deterministica: a parita' di scarto vince la prima
    assegnazione nell'ordine di itertools.product."""
    sizes: Dict[str, int] = {}
    for image in images:
        source = source_of(image.name)
        sizes[source] = sizes.get(source, 0) + 1
    sources = sorted(sizes, key=lambda name: (-sizes[name], name))
    targets = [ratio * len(images) for ratio in ratios]
    clients = range(len(ratios))
    if len(ratios) ** len(sources) > 2_000_000:
        raise ValueError(f"Troppe combinazioni fonti/client ({len(sources)} fonti, {len(ratios)} client)")

    best, best_error = None, float("inf")
    for assignment in itertools.product(clients, repeat=len(sources)):
        totals = [0] * len(ratios)
        for source, client in zip(sources, assignment):
            totals[client] += sizes[source]
        if 0 in totals:
            continue
        error = sum(abs(total - target) for total, target in zip(totals, targets))
        if error < best_error:
            best, best_error = assignment, error
    if best is None:
        raise ValueError("Meno fonti che client: impossibile uno split per fonte")
    return [[source for source, client in zip(sources, best) if client == index] for index in clients]


def _class_counts(images: List[Path], num_classes: int) -> List[int]:
    counts = [0] * num_classes
    for image in images:
        label = _label_of(image)
        if label.is_file():
            for line in label.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    counts[int(line.split()[0])] += 1
    return counts


def write_client_yamls(settings: Settings) -> Optional[dict]:
    """Per le modalita' shared, shared-val e noniid prepara in <run>/data/client_<id>/
    le cartelle train/ e val/ del client, fatte di link simbolici alle immagini
    gia' create da prepare_data.py, e il relativo YAML. Una cartella per client
    (e non elenchi di file) perche':
    - il trainer YOLO-World di Ultralytics vuole un unico percorso per split;
    - Ultralytics salva la cache delle etichette accanto alla cartella labels/:
      cosi' ogni client ha la sua, invece di sovrascrivere quelle di
      federated_data/ o scriverle in contemporanea all'altro client.
    In modalita' split si usano direttamente i YAML di prepare_data.py.

    In modalita' noniid restituisce (e salva in <run>/data/split.json) un
    resoconto dello split: fonti, immagini e distribuzione delle classi per
    client."""
    if settings.data_mode == "split":
        return None
    clients = range(settings.num_clients)
    for partition_id in clients:
        source = settings.data_dir / f"client_{partition_id}.yaml"
        if not source.is_file():
            raise FileNotFoundError(f"{source} non trovato: esegui prima prepare_data.py")
    names = read_class_names(settings.data_dir / "client_0.yaml")

    def images_dirs(split: str, partitions) -> List[Path]:
        return [settings.data_dir / f"client_{index}" / "images" / split for index in partitions]

    train_sets = {}
    report = None
    if settings.data_mode == "noniid":
        # tutto il train PPE (unione dei train dei client di prepare_data.py)
        # ridiviso per fonte
        all_train = _images_in(images_dirs("train", clients))
        ratios = parse_split_ratio(settings.split_ratio, settings.num_clients)
        assignment = partition_by_source(all_train, ratios)
        report = {"split_ratio_target": ratios, "clients": {}}
        for partition_id, sources in enumerate(assignment):
            train_sets[partition_id] = [image for image in all_train if source_of(image.name) in sources]
            counts = _class_counts(train_sets[partition_id], len(names))
            total = max(sum(counts), 1)
            report["clients"][partition_id] = {
                "sources": sources,
                "images": len(train_sets[partition_id]),
                "share": len(train_sets[partition_id]) / len(all_train),
                "class_share": {name: counts[index] / total for index, name in enumerate(names)},
            }
    else:
        for partition_id in clients:
            train_sources = clients if settings.data_mode == "shared" else [partition_id]
            train_sets[partition_id] = _images_in(images_dirs("train", train_sources))
    val_images = _images_in(images_dirs("val", clients))

    for partition_id in clients:
        client_root = settings.run_dir / "data" / f"client_{partition_id}"
        _link_split(client_root / "train", train_sets[partition_id])
        _link_split(client_root / "val", val_images)
        config = {
            "path": str(client_root),
            "train": "train/images",
            "val": "val/images",
            "names": {index: name for index, name in enumerate(names)},
        }
        with open(settings.client_yaml(partition_id), "w", encoding="utf-8") as handle:
            yaml.safe_dump(config, handle, sort_keys=False)
    if report is not None:
        with open(settings.run_dir / "data" / "split.json", "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)
    return report
