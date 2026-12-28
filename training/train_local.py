"""Entraînement YOLO11 personnalisé (local GPU ou serveur/Colab).

Exemple :
    python training/train_local.py --data datasets/table_states/data.yaml --model yolo11n.pt --epochs 80
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tuning YOLO11 pour AI Restaurant.")
    parser.add_argument("--data", default=str(ROOT / "datasets" / "table_states" / "data.yaml"), help="Chemin vers data.yaml.")
    parser.add_argument("--model", default="yolo11n.pt", help="Modèle de base (yolo11n.pt, yolo11s.pt...).")
    parser.add_argument("--epochs", type=int, default=80, help="Nombre d'époques.")
    parser.add_argument("--imgsz", type=int, default=640, help="Taille des images.")
    parser.add_argument("--batch", type=int, default=16, help="Taille de batch.")
    parser.add_argument("--patience", type=int, default=20, help="Arrêt anticipé si stagnation.")
    parser.add_argument("--freeze", type=int, default=10, help="Nombre de couches gelées (0 = aucune).")
    parser.add_argument("--lr0", type=float, default=0.0004, help="Taux d'apprentissage initial.")
    parser.add_argument("--device", default="auto", help="auto, cpu, 0...")
    parser.add_argument("--name", default="table_states_yolo11n", help="Nom du run dans runs/detect/.")
    args = parser.parse_args()

    device = "0" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device)
    print(f"[INFO] Modèle : {args.model} | Device : {device} | Epochs : {args.epochs}")

    model = YOLO(args.model)
    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=args.patience,
        device=device,
        project=str(ROOT / "runs" / "detect"),
        name=args.name,
        # Petit dataset : backbone gelé et apprentissage doux. Avec les réglages
        # automatiques, l'entraînement est instable et le mAP s'effondre.
        freeze=args.freeze,
        optimizer="AdamW",
        lr0=args.lr0,
        lrf=0.05,
        cos_lr=True,
        warmup_epochs=2,
        warmup_bias_lr=0.0,
        # Augmentations adaptées à un restaurant (éclairage, angle, monde)
        hsv_h=0.015,
        hsv_s=0.6,
        hsv_v=0.45,
        degrees=5.0,
        translate=0.08,
        scale=0.35,
        fliplr=0.5,
        mosaic=0.8,
        close_mosaic=10,
        seed=42,
        plots=True,
    )

    best_path = Path(results.save_dir) / "weights" / "best.pt"
    if best_path.is_file():
        models_dir = ROOT / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        dest = models_dir / "best.pt"
        shutil.copy2(best_path, dest)
        print(f"[OK] Meilleur modèle copié vers : {dest}")

    print("\n[INFO] Évaluation sur le split val...")
    metrics = YOLO(str(best_path)).val(data=args.data, imgsz=args.imgsz, device=device)
    print(f"  mAP@50    : {metrics.box.map50:.4f}")
    print(f"  mAP@50-95 : {metrics.box.map:.4f}")
    print(f"  Precision : {metrics.box.mp:.4f}")
    print(f"  Recall    : {metrics.box.mr:.4f}")


if __name__ == "__main__":
    main()
