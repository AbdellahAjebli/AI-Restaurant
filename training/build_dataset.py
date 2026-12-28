"""Reconstruit le dataset YOLO `datasets/table_states` à partir des annotations du dépôt.

Deux sources :
- des photos COCO 2017, non redistribuées ici : ce script les télécharge depuis le stockage officiel ;
- des images de vidéo MEVA (caméra fixe d'un espace café, CC BY 4.0), livrées dans `dataset/meva_g421/`.

Il écrit les labels et trois fichiers : `data.yaml` (tout), `data_photos.yaml` et `data_video.yaml`
(mêmes images d'entraînement, mais test limité à une seule source).

Exemple :
    python training/build_dataset.py
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
ANNOTATIONS = Path(__file__).resolve().parent / "dataset" / "annotations.json"
VIDEO_DIR = Path(__file__).resolve().parent / "dataset" / "meva_g421"
BASE_URL = "https://s3.amazonaws.com/images.cocodataset.org"


def download(url: str, dest: Path) -> None:
    if dest.is_file() and dest.stat().st_size > 0:
        return
    tmp = dest.with_suffix(".part")
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=30) as src, tmp.open("wb") as out:
                shutil.copyfileobj(src, out)
            tmp.replace(dest)
            return
        except OSError:
            if attempt == 2:
                raise


def main() -> None:
    parser = argparse.ArgumentParser(description="Télécharge et prépare le dataset d'état des tables.")
    parser.add_argument("--output", default=str(ROOT / "datasets" / "table_states"))
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    out_dir = Path(args.output).resolve()
    data = json.loads(ANNOTATIONS.read_text(encoding="utf-8"))
    names = data["classes"]
    for split in ("train", "val", "test"):
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    images: Counter[str] = Counter()
    boxes: Counter[tuple[str, int]] = Counter()
    jobs = []
    test_lists: dict[str, list[str]] = {"photos": [], "video": []}
    video = json.loads((VIDEO_DIR / "annotations.json").read_text(encoding="utf-8"))
    for item in data["images"] + video["images"]:
        split = item["split"]
        lines = [" ".join(str(v) for v in box) for box in item["boxes"]]
        label = out_dir / "labels" / split / (Path(item["file"]).stem + ".txt")
        label.write_text("\n".join(lines) + "\n", encoding="utf-8")
        dest = out_dir / "images" / split / item["file"]
        from_video = "video" in item
        if from_video:
            shutil.copy2(VIDEO_DIR / item["file"], dest)
        else:
            jobs.append((f"{BASE_URL}/{item['source']}/{item['file']}", dest))
        if split == "test":
            test_lists["video" if from_video else "photos"].append(dest.as_posix())
        images[split] += 1
        boxes.update((split, box[0]) for box in item["boxes"])

    print(f"Téléchargement de {len(jobs)} images COCO...")
    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(lambda job: download(*job), jobs))

    def write_yaml(name: str, test: str) -> None:
        lines = [f"path: {out_dir.as_posix()}", "train: images/train", "val: images/val", f"test: {test}", "names:"]
        lines += [f"  {i}: {n}" for i, n in enumerate(names)]
        (out_dir / name).write_text("\n".join(lines) + "\n", encoding="utf-8")

    write_yaml("data.yaml", "images/test")
    for source, paths in test_lists.items():
        (out_dir / f"test_{source}.txt").write_text("\n".join(paths) + "\n", encoding="utf-8")
        write_yaml(f"data_{source}.yaml", f"test_{source}.txt")

    print(f"{'split':8s}{'images':>8s}" + "".join(f"{n:>16s}" for n in names))
    for split in ("train", "val", "test"):
        print(f"{split:8s}{images[split]:8d}" + "".join(f"{boxes[split, i]:16d}" for i in range(len(names))))
    print(f"Dataset prêt : {out_dir / 'data.yaml'}")


if __name__ == "__main__":
    main()
