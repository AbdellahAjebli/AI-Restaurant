"""Entraîne le modèle qui distingue les serveurs des clients (`models/personnel.pt`).

Les photos (COCO 2017 et Open Images) ne sont pas redistribuées : le script les télécharge
depuis leur stockage officiel, puis découpe chaque personne annotée dans
`dataset/staff_annotations.json`.

Exemples :
    python training/train_staff.py                 # prépare, entraîne, évalue
    python training/train_staff.py --evaluate-only # évalue models/personnel.pt
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import sys

import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.staff import STAFF_LABEL, person_crop  # noqa: E402
from training.build_dataset import download  # noqa: E402

ANNOTATIONS = Path(__file__).resolve().parent / "dataset" / "staff_annotations.json"
CROP_SIZE = 320


def build(out_dir: Path, workers: int) -> None:
    data = json.loads(ANNOTATIONS.read_text(encoding="utf-8"))
    photos = out_dir / "photos"
    crops = out_dir / "crops"
    photos.mkdir(parents=True, exist_ok=True)
    print(f"Téléchargement de {len(data['images'])} photos...")
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(lambda item: download(item["url"], photos / item["file"]), data["images"]))

    shutil.rmtree(crops, ignore_errors=True)
    for item in data["images"]:
        photo = cv2.imread(str(photos / item["file"]))
        h, w = photo.shape[:2]
        for i, (label, x1, y1, x2, y2) in enumerate(item["people"]):
            crop = person_crop(photo, (x1 * w, y1 * h, x2 * w, y2 * h))
            if crop.shape[0] > CROP_SIZE:
                crop = cv2.resize(crop, (CROP_SIZE, CROP_SIZE), interpolation=cv2.INTER_AREA)
            folder = crops / item["split"] / label
            folder.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(folder / f"{Path(item['file']).stem}_{i}.jpg"), crop)


def evaluate(weights: Path, crops: Path, threshold: float) -> None:
    model = YOLO(str(weights))
    index = next(i for i, name in model.names.items() if name == STAFF_LABEL)
    for split in ("val", "test"):
        counted = {}
        for label in ("serveur", "client"):
            files = sorted(str(p) for p in (crops / split / label).glob("*.jpg"))
            results = model.predict(files, imgsz=224, batch=32, verbose=False)
            as_staff = sum(float(r.probs.data[index]) >= threshold for r in results)
            counted[label] = (as_staff, len(files))
        found, staff = counted["serveur"]
        lost, clients = counted["client"]
        print(
            f"{split:5s} serveurs comptés comme clients : {staff - found}/{staff} ({(staff - found) / staff:.0%})"
            f"  |  clients pris pour des serveurs : {lost}/{clients} ({lost / clients:.0%})"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Entraîne le modèle serveur / client.")
    parser.add_argument("--data", default=str(ROOT / "datasets" / "staff"))
    parser.add_argument("--model", default="yolo11n-cls.pt")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.data).resolve()
    build(out_dir, args.workers)
    weights = ROOT / "models" / "personnel.pt"
    if not args.evaluate_only:
        model = YOLO(args.model)
        model.train(
            data=str(out_dir / "crops"),
            epochs=args.epochs,
            imgsz=224,
            batch=32,
            device=args.device,
            workers=3,
            project=str(ROOT / "runs"),
            name="staff",
            exist_ok=True,
            optimizer="AdamW",
            lr0=0.0005,
            lrf=0.05,
            cos_lr=True,
            seed=42,
            scale=0.5,
            erasing=0.3,
            dropout=0.2,
            plots=False,
        )
        shutil.copy2(model.trainer.best, weights)
        print(f"Modèle enregistré : {weights}")
    evaluate(weights, out_dir / "crops", args.threshold)


if __name__ == "__main__":
    main()
