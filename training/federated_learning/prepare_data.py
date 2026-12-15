"""
Divide un dataset YOLO GIA' separato in train/val/test tra i client federati:

  - la cartella TRAIN viene divisa tra gli N client (nessuna sovrapposizione
    tra un client e l'altro);
  - la cartella VAL viene divisa allo stesso modo, cosi' ogni client ha un
    proprio set di validazione locale per il metodo evaluate();
  - la cartella TEST NON viene toccata ne' copiata: resta esattamente dove
    l'hai gia' (nessuna duplicazione dati), e viene solo referenziata in
    test.yaml. E' l'unico set che nessun client vede mai durante il
    training, usato solo alla fine da evaluate_global.py. Se immagini ed
    etichette del test stanno in cartelle non nella struttura YOLO (come
    CHVG: imagesTEST/images e labels_TEST/labels), passa --test-labels-dir:
    viene creata <output>/test/ con due link simbolici images/ e labels/.

Uso con train/val di PPE e test di CHVG (setup attuale):

    python prepare_data.py \
        --train-dir <PPE>/train --val-dir <PPE>/val \
        --test-dir ../CHVG-Dataset/imagesTEST/images \
        --test-labels-dir ../CHVG-Dataset/labels_TEST/labels \
        --output federated_data --num-clients 2

    Solo il test (senza ridividere train/val): aggiungi --only-test.

Ogni <split>-dir deve avere la struttura YOLO standard:

    <split>-dir/
        images/*.jpg (.png, ...)
        labels/*.txt
"""
from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

from fl_data import IMAGE_EXTENSIONS

# Deve rispecchiare l'ordine delle classi usato nei file labels/*.txt
# (l'indice nella lista = class id nel file YOLO). Nel data.yaml
# originale e' person=0, helmet=1, vest=2.
DEFAULT_CLASS_NAMES = ["person", "helmet", "vest"]


def find_pairs(split_dir: Path) -> list[tuple[Path, Path | None]]:
    images_dir = split_dir / "images"
    labels_dir = split_dir / "labels"
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Cartella immagini non trovata: {images_dir}")
    if not labels_dir.is_dir():
        raise FileNotFoundError(f"Cartella etichette non trovata: {labels_dir}")

    label_index = {p.stem: p for p in labels_dir.rglob("*.txt")}
    image_paths = sorted(p for p in images_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)
    if not image_paths:
        raise RuntimeError(f"Nessuna immagine trovata in {images_dir}")

    pairs: list[tuple[Path, Path | None]] = [(p, label_index.get(p.stem)) for p in image_paths]
    matched = sum(1 for _, label in pairs if label is not None)
    unmatched = len(pairs) - matched
    print(f"{split_dir.name}: {len(pairs)} immagini | con etichetta: {matched} | senza: {unmatched}")

    if matched == 0:
        raise RuntimeError(
            f"Nessuna etichetta abbinata a nessuna immagine in {split_dir}: "
            "i nomi file (senza estensione) di immagini e .txt devono coincidere."
        )
    if unmatched > len(pairs) * 0.3:
        print(
            f"ATTENZIONE: in {split_dir.name} piu' del 30% delle immagini non ha "
            "un'etichetta corrispondente (trattate come 'nessun oggetto'). Se non "
            "te lo aspetti, controlla i nomi dei file prima di proseguire."
        )
    return pairs


def split_across_clients(
    pairs: list[tuple[Path, Path | None]], num_clients: int, seed: int
) -> list[list[tuple[Path, Path | None]]]:
    shuffled = pairs[:]
    random.Random(seed).shuffle(shuffled)
    chunk_size = len(shuffled) // num_clients
    chunks = []
    for client_id in range(num_clients):
        start = client_id * chunk_size
        end = None if client_id == num_clients - 1 else (client_id + 1) * chunk_size
        chunks.append(shuffled[start:end])
    return chunks


def copy_pair(image_path: Path, label_path: Path | None, dest_root: Path, split: str) -> None:
    images_out = dest_root / "images" / split
    labels_out = dest_root / "labels" / split
    images_out.mkdir(parents=True, exist_ok=True)
    labels_out.mkdir(parents=True, exist_ok=True)

    shutil.copy2(image_path, images_out / image_path.name)
    if label_path is not None:
        shutil.copy2(label_path, labels_out / label_path.name)
    else:
        # immagine senza oggetti: YOLO richiede comunque il file, anche vuoto
        (labels_out / f"{image_path.stem}.txt").touch()


def write_data_yaml(
    path: Path, dataset_root: Path, class_names: list[str], train_rel: str, val_rel: str
) -> None:
    lines = [f"path: {dataset_root.resolve()}", f"train: {train_rel}", f"val: {val_rel}", "names:"]
    for idx, name in enumerate(class_names):
        lines.append(f"  {idx}: {name}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train-dir", type=Path, help="cartella train esistente (images/+labels/)")
    parser.add_argument("--val-dir", type=Path, help="cartella val esistente (images/+labels/)")
    parser.add_argument("--test-dir", required=True, type=Path, help="cartella test esistente (images/+labels/) — non viene copiata")
    parser.add_argument(
        "--test-labels-dir", type=Path, default=None,
        help="se indicata, --test-dir e' la cartella delle sole immagini e questa quella delle etichette",
    )
    parser.add_argument("--only-test", action="store_true", help="scrive solo test.yaml, senza toccare i client")
    parser.add_argument("--output", required=True, type=Path, help="cartella di output per i client (federated_data)")
    parser.add_argument("--num-clients", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--class-names", nargs="+", default=DEFAULT_CLASS_NAMES)
    args = parser.parse_args()

    output_root = args.output
    output_root.mkdir(parents=True, exist_ok=True)

    # --- test: nessuna copia, si referenzia la cartella originale cosi' com'e' ---
    test_root = args.test_dir
    if args.test_labels_dir is not None:
        # Ultralytics trova le etichette sostituendo /images/ con /labels/ nel
        # percorso di ogni immagine: serve quindi una cartella con images/ e
        # labels/ affiancate, che qui creiamo con link simbolici. images/ deve
        # essere una cartella vera con un link per file: Ultralytics risolve
        # il percorso della cartella (resolve()), e un link alla cartella
        # intera lo farebbe tornare a quella originale, senza labels/ accanto.
        test_root = output_root / "test"
        images_out = test_root / "images"
        if images_out.is_symlink():
            images_out.unlink()
        images_out.mkdir(parents=True, exist_ok=True)
        for image_path in sorted(args.test_dir.iterdir()):
            link = images_out / image_path.name
            if image_path.suffix.lower() in IMAGE_EXTENSIONS and not link.is_symlink():
                link.symlink_to(image_path.resolve())
        labels_link = test_root / "labels"
        if labels_link.is_symlink():
            labels_link.unlink()
        labels_link.symlink_to(args.test_labels_dir.resolve(), target_is_directory=True)
    find_pairs(test_root)
    write_data_yaml(output_root / "test.yaml", test_root, args.class_names, train_rel="images", val_rel="images")
    print(f"test.yaml -> punta a {test_root.resolve()} (nessuna copia)")
    if args.only_test:
        return
    if args.train_dir is None or args.val_dir is None:
        parser.error("--train-dir e --val-dir sono obbligatori (a meno di --only-test)")

    # --- train e val esistenti, divisi tra gli N client ---
    train_pairs = find_pairs(args.train_dir)
    val_pairs = find_pairs(args.val_dir)

    train_chunks = split_across_clients(train_pairs, args.num_clients, args.seed)
    val_chunks = split_across_clients(val_pairs, args.num_clients, args.seed + 1)

    for client_id in range(args.num_clients):
        client_root = output_root / f"client_{client_id}"
        for image_path, label_path in train_chunks[client_id]:
            copy_pair(image_path, label_path, client_root, split="train")
        for image_path, label_path in val_chunks[client_id]:
            copy_pair(image_path, label_path, client_root, split="val")

        write_data_yaml(
            output_root / f"client_{client_id}.yaml", client_root, args.class_names,
            train_rel="images/train", val_rel="images/val",
        )
        print(f"client_{client_id}: train={len(train_chunks[client_id])} val={len(val_chunks[client_id])}")

    print(f"\nFatto. File .yaml creati in: {output_root}")


if __name__ == "__main__":
    main()