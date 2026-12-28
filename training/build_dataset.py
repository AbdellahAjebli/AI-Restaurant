"""Reconstruit le dataset YOLO `datasets/table_states` à partir des annotations du dépôt.

Les images viennent de COCO 2017 et ne sont pas redistribuées ici : ce script les
télécharge depuis le stockage officiel, puis écrit les labels et `data.yaml`.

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

    out_dir = Path(args.output)
    data = json.loads(ANNOTATIONS.read_text(encoding="utf-8"))
    names = data["classes"]
    for split in ("train", "val", "test"):
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    images: Counter[str] = Counter()
    boxes: Counter[tuple[str, int]] = Counter()
    jobs = []
    for item in data["images"]:
        split = item["split"]
        lines = [" ".join(str(v) for v in box) for box in item["boxes"]]
        label = out_dir / "labels" / split / (Path(item["file"]).stem + ".txt")
        label.write_text("\n".join(lines) + "\n", encoding="utf-8")
        jobs.append((f"{BASE_URL}/{item['source']}/{item['file']}", out_dir / "images" / split / item["file"]))
        images[split] += 1
        boxes.update((split, box[0]) for box in item["boxes"])

    print(f"Téléchargement de {len(jobs)} images COCO...")
    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(lambda job: download(*job), jobs))

    yaml_lines = [f"path: {out_dir.resolve().as_posix()}", "train: images/train", "val: images/val", "test: images/test", "names:"]
    yaml_lines += [f"  {i}: {name}" for i, name in enumerate(names)]
    (out_dir / "data.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

    print(f"{'split':8s}{'images':>8s}" + "".join(f"{n:>16s}" for n in names))
    for split in ("train", "val", "test"):
        print(f"{split:8s}{images[split]:8d}" + "".join(f"{boxes[split, i]:16d}" for i in range(len(names))))
    print(f"Dataset prêt : {out_dir / 'data.yaml'}")


if __name__ == "__main__":
    main()
