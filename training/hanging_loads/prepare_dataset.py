#!/usr/bin/env python3
"""
Prepara HangCon per un training YOLO (Ultralytics) single-class.

Per ogni split (train/val/test):
  - legge le label YOLO di exp3 (classi: 0=Hanging object, 1=Rope, 2=Hanging object with rope)
  - tiene SOLO le righe con classe == --keep-class (default 2) e le rimappa a classe 0
  - crea una nuova struttura compatibile con Ultralytics:
        OUT/<split>/images/<nome>.jpg   (symlink per-file all'immagine originale, oppure copia)
        OUT/<split>/labels/<nome>.txt   (label filtrate; file vuoto = immagine di background)
  - scrive OUT/hangcon_cls2.yaml

Perché symlink per-file e non della cartella: Ultralytics fa .resolve() sui path del
yaml, quindi una cartella images/ symlinkata verrebbe risolta all'originale e cercherebbe
le label nella cartella labels/ originale (che contiene solo le sottocartelle COCO/VOC/YOLO).

Uso:
  python prepare_dataset.py --src /data/HangCon --out /data/HangCon_cls2
"""
import argparse
import os
import shutil
from pathlib import Path

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
SPLITS = ("train", "val", "test")


def find_label_dir(split_dir: Path, exp_name: str) -> Path:
    """Cerca ricorsivamente sotto <split>/labels la cartella <exp_name> (es. labels_yolo_exp3)."""
    labels_root = split_dir / "labels"
    hits = [p for p in labels_root.rglob(exp_name) if p.is_dir()]
    if not hits:
        raise FileNotFoundError(f"Nessuna cartella '{exp_name}' sotto {labels_root}")
    if len(hits) > 1:
        raise RuntimeError(f"Più cartelle '{exp_name}' trovate sotto {labels_root}: {hits}. "
                           f"Passa --label-subdir esplicito.")
    return hits[0]


def filter_label_file(src: Path, keep_class: int):
    """Ritorna (righe tenute rimappate a classe 0, n. righe scartate, n. righe malformate)."""
    kept, dropped, bad = [], 0, 0
    if not src.exists():
        return kept, dropped, bad
    for line in src.read_text().splitlines():
        parts = line.split()
        if not parts:
            continue
        if len(parts) != 5:
            bad += 1
            continue
        try:
            cls = int(float(parts[0]))
            x, y, w, h = map(float, parts[1:])
        except ValueError:
            bad += 1
            continue
        if cls != keep_class:
            dropped += 1
            continue
        # clip difensivo: alcune coordinate hanno rumore numerico (es. 0.0687500000000009)
        x, y = min(max(x, 0.0), 1.0), min(max(y, 0.0), 1.0)
        w, h = min(max(w, 0.0), 1.0), min(max(h, 0.0), 1.0)
        if w <= 0 or h <= 0:
            bad += 1
            continue
        kept.append(f"0 {x:.6f} {y:.6f} {w:.6f} {h:.6f}")
    return kept, dropped, bad


def link_or_copy(src: Path, dst: Path, copy: bool):
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if copy:
        shutil.copy2(src, dst)
    else:
        os.symlink(src.resolve(), dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, type=Path, help="root HangCon (contiene train/ val/ test/)")
    ap.add_argument("--out", required=True, type=Path, help="root del dataset preparato")
    ap.add_argument("--exp", default="labels_yolo_exp3", help="nome cartella label da usare")
    ap.add_argument("--label-subdir", default=None,
                    help="path relativo a <split>/ della cartella label, se l'auto-ricerca fallisce "
                         "(es. labels/YOLO/labels_yolo_exp3)")
    ap.add_argument("--keep-class", type=int, default=2, help="id classe da tenere (exp3: 2 = Hanging object with rope)")
    ap.add_argument("--drop-empty", action="store_true",
                    help="scarta le immagini senza istanze della classe (default: tenute come background)")
    ap.add_argument("--drop-empty-splits", nargs="+", default=["train"],
                    help="split su cui applicare --drop-empty (default solo train; val/test restano completi)")
    ap.add_argument("--copy", action="store_true", help="copia le immagini invece di creare symlink")
    ap.add_argument("--class-name", default="hanging_object_with_rope")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    present_splits = []

    for split in SPLITS:
        split_dir = args.src / split
        if not split_dir.is_dir():
            print(f"[WARN] split '{split}' non trovato in {args.src}, salto")
            continue
        present_splits.append(split)
        img_dir = split_dir / "images"
        lbl_dir = (split_dir / args.label_subdir) if args.label_subdir else find_label_dir(split_dir, args.exp)

        out_img = args.out / split / "images"
        out_lbl = args.out / split / "labels"
        out_img.mkdir(parents=True, exist_ok=True)
        out_lbl.mkdir(parents=True, exist_ok=True)

        imgs = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXTS)
        st = dict(images=0, with_obj=0, background=0, skipped_empty=0, boxes=0,
                  dropped_other=0, malformed=0, missing_label=0)
        for img in imgs:
            lbl_src = lbl_dir / f"{img.stem}.txt"
            if not lbl_src.exists():
                st["missing_label"] += 1
            kept, dropped, bad = filter_label_file(lbl_src, args.keep_class)
            st["dropped_other"] += dropped
            st["malformed"] += bad
            if not kept and args.drop_empty and split in args.drop_empty_splits:
                st["skipped_empty"] += 1
                continue
            link_or_copy(img, out_img / img.name, args.copy)
            (out_lbl / f"{img.stem}.txt").write_text("\n".join(kept) + ("\n" if kept else ""))
            st["images"] += 1
            st["boxes"] += len(kept)
            st["with_obj" if kept else "background"] += 1

        print(f"[{split}] label da: {lbl_dir}")
        print(f"[{split}] " + ", ".join(f"{k}={v}" for k, v in st.items()))

    yaml_path = args.out / "hangcon_cls2.yaml"
    lines = [f"path: {args.out.resolve()}"]
    for s in present_splits:
        lines.append(f"{s}: {s}/images")
    lines += ["names:", f"  0: {args.class_name}"]
    yaml_path.write_text("\n".join(lines) + "\n")
    print(f"\nScritto {yaml_path}")


if __name__ == "__main__":
    main()