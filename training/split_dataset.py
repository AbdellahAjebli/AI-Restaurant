"""Découpe un dataset annoté au format YOLO en train / val / test et vérifie les classes.

Structure attendue en entrée (--images et --labels) :
    raw_annotated/
      ├── images/   (ou directement .jpg/.png + .txt dans le même dossier)
      └── labels/

Exemple :
    python training/split_dataset.py --images datasets/annotated/images --labels datasets/annotated/labels
    python training/split_dataset.py --images datasets/annotated --labels datasets/annotated
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import random
import shutil

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
CLASS_NAMES = {
    0: "table_libre",
    1: "table_occupee",
    2: "table_sale",
}
ROOT = Path(__file__).resolve().parents[1]


def inspect_label(label_path: Path) -> tuple[Counter[int], list[str]]:
    counts: Counter[int] = Counter()
    errors: list[str] = []
    if not label_path.is_file():
        return counts, errors

    for line_no, raw in enumerate(label_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 5:
            errors.append(f"{label_path.name}:{line_no} -> format invalide")
            continue
        try:
            cls_id = int(parts[0])
            coords = [float(x) for x in parts[1:5]]
        except ValueError:
            errors.append(f"{label_path.name}:{line_no} -> valeurs non numériques")
            continue
        if cls_id not in CLASS_NAMES:
            errors.append(f"{label_path.name}:{line_no} -> classe inconnue {cls_id}")
        if any(c < 0.0 or c > 1.0 for c in coords):
            errors.append(f"{label_path.name}:{line_no} -> coordonnées hors [0,1]")
        counts[cls_id] += 1
    return counts, errors


def main() -> None:
    parser = argparse.ArgumentParser(description="Split train/val/test d'un dataset YOLO annoté.")
    parser.add_argument("--images", required=True, help="Dossier des images annotées.")
    parser.add_argument("--labels", required=True, help="Dossier des fichiers .txt YOLO.")
    parser.add_argument("--output", default=str(ROOT / "datasets" / "table_states"), help="Dossier de sortie YOLO.")
    parser.add_argument("--train", type=float, default=0.70, help="Proportion train.")
    parser.add_argument("--val", type=float, default=0.20, help="Proportion val.")
    parser.add_argument("--seed", type=int, default=42, help="Graine aléatoire pour reproductibilité.")
    args = parser.parse_args()

    img_dir = Path(args.images)
    lbl_dir = Path(args.labels)
    out_dir = Path(args.output)

    if args.train + args.val >= 1.0:
        raise SystemExit("[ERREUR] train + val doit être strictement inférieur à 1.0 pour garder un split test.")

    images = sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)
    if not images:
        raise SystemExit(f"[ERREUR] Aucune image trouvée dans : {img_dir}")

    pairs = []
    missing_labels = 0
    all_errors: list[str] = []
    class_totals: Counter[int] = Counter()

    for img in images:
        lbl = lbl_dir / f"{img.stem}.txt"
        if not lbl.is_file():
            missing_labels += 1
        counts, errs = inspect_label(lbl)
        class_totals.update(counts)
        all_errors.extend(errs)
        pairs.append((img, lbl if lbl.is_file() else None))

    rng = random.Random(args.seed)
    rng.shuffle(pairs)

    n = len(pairs)
    n_train = int(n * args.train)
    n_val = int(n * args.val)
    splits = {
        "train": pairs[:n_train],
        "val": pairs[n_train : n_train + n_val],
        "test": pairs[n_train + n_val :],
    }

    for split_name, items in splits.items():
        (out_dir / "images" / split_name).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split_name).mkdir(parents=True, exist_ok=True)
        for img, lbl in items:
            shutil.copy2(img, out_dir / "images" / split_name / img.name)
            dest_lbl = out_dir / "labels" / split_name / f"{img.stem}.txt"
            if lbl is not None:
                shutil.copy2(lbl, dest_lbl)
            else:
                dest_lbl.write_text("", encoding="utf-8")

    # Copier un data.yaml local prêt à l'emploi
    yaml_text = (
        f"path: {out_dir.resolve().as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n\n"
        "names:\n"
        "  0: table_libre\n"
        "  1: table_occupee\n"
        "  2: table_sale\n"
    )
    (out_dir / "data.yaml").write_text(yaml_text, encoding="utf-8")

    print("=== RÉSUMÉ DU SPLIT ===")
    print(f"Total images    : {n}")
    print(f"Labels manquants: {missing_labels} (fichiers vides créés)")
    for s, items in splits.items():
        print(f"  {s:5s} : {len(items)} image(s)")

    print("\n=== DISTRIBUTION DES CLASSES (boîtes) ===")
    for cid, cname in CLASS_NAMES.items():
        print(f"  {cid} ({cname:13s}) : {class_totals[cid]}")

    if all_errors:
        print(f"\n[ATTENTION] {len(all_errors)} avertissement(s) d'annotation :")
        for e in all_errors[:15]:
            print("  -", e)
    print(f"\nDataset prêt dans : {out_dir.resolve()}")
    print(f"Fichier YAML      : {(out_dir / 'data.yaml').resolve()}")


if __name__ == "__main__":
    main()
