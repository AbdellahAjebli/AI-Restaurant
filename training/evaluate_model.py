"""Évaluation quantitative & benchmark FPS pour le rapport de vision artificielle.

Exemples :
    # Benchmark vitesse sur la vidéo de test (fonctionne immédiatement avec yolo11n.pt) :
    python training/evaluate_model.py --model yolo11n.pt --video data/restaurant.mp4 --max-frames 100

    # Évaluation complète mAP / Precision / Recall après entraînement :
    python training/evaluate_model.py --model models/best.pt --data datasets/table_states/data.yaml --split test
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import time

import cv2
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def benchmark_video(model: YOLO, video_path: Path, imgsz: int, device: str, max_frames: int) -> dict:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Impossible d'ouvrir la vidéo : {video_path}")

    times = []
    detections = []
    count = 0

    while count < max_frames:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        t0 = time.perf_counter()
        res = model.predict(frame, imgsz=imgsz, device=device, verbose=False)[0]
        dt = time.perf_counter() - t0
        # Ignorer la 1re image (temps de chauffe/warmup)
        if count > 0:
            times.append(dt)
        detections.append(len(res.boxes) if res.boxes is not None else 0)
        count += 1

    cap.release()
    avg_ms = (sum(times) / len(times) * 1000.0) if times else 0.0
    fps = (1000.0 / avg_ms) if avg_ms > 0 else 0.0
    avg_det = (sum(detections) / len(detections)) if detections else 0.0
    return {
        "video": video_path.name,
        "frames_tested": count,
        "imgsz": imgsz,
        "device": device,
        "avg_latency_ms": round(avg_ms, 2),
        "avg_fps": round(fps, 2),
        "avg_detections_per_frame": round(avg_det, 2),
    }


def evaluate_dataset(model: YOLO, data_yaml: Path, split: str, imgsz: int, device: str) -> dict:
    metrics = model.val(data=str(data_yaml), split=split, imgsz=imgsz, device=device, plots=True)
    per_class = {}
    names = model.names or {}
    # ap_class_index : une classe absente du split n'a pas de ligne dans ap50.
    for row, cls_id in enumerate(metrics.box.ap_class_index.tolist()):
        per_class[names.get(cls_id, str(cls_id))] = {
            "precision": round(float(metrics.box.p[row]), 4),
            "recall": round(float(metrics.box.r[row]), 4),
            "mAP50": round(float(metrics.box.ap50[row]), 4),
            "mAP50_95": round(float(metrics.box.ap[row]), 4),
        }
    return {
        "data_yaml": data_yaml.name,
        "split": split,
        "mAP50": round(float(metrics.box.map50), 4),
        "mAP50_95": round(float(metrics.box.map), 4),
        "precision": round(float(metrics.box.mp), 4),
        "recall": round(float(metrics.box.mr), 4),
        "per_class": per_class,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Évaluation YOLO11 & benchmark FPS.")
    parser.add_argument("--model", default="yolo11n.pt", help="Chemin du modèle .pt.")
    parser.add_argument("--data", default="", help="Chemin vers data.yaml (optionnel).")
    parser.add_argument("--split", default="test", choices=["val", "test"], help="Split à évaluer.")
    parser.add_argument("--video", default=str(ROOT / "data" / "restaurant.mp4"), help="Vidéo pour le benchmark FPS.")
    parser.add_argument("--imgsz", type=int, default=480, help="Taille d'image.")
    parser.add_argument("--max-frames", type=int, default=60, help="Nombre d'images max pour le benchmark.")
    parser.add_argument("--device", default="auto", help="auto, cpu, 0...")
    args = parser.parse_args()

    device = "0" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device)
    model_path = Path(args.model)
    if not model_path.is_absolute() and (ROOT / model_path).exists():
        model_path = ROOT / model_path

    print(f"[INFO] Chargement : {model_path} (device={device})")
    model = YOLO(str(model_path))

    report = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "model": str(model_path.name),
        "device": device,
        "torch_cuda": torch.cuda.is_available(),
    }

    vid_path = Path(args.video)
    if not vid_path.is_absolute():
        vid_path = ROOT / vid_path
    if vid_path.is_file():
        print(f"[BENCH] Vitesse sur {vid_path.name} ({args.max_frames} images, imgsz={args.imgsz})...")
        report["video_benchmark"] = benchmark_video(model, vid_path, args.imgsz, device, args.max_frames)
        vb = report["video_benchmark"]
        print(f"  -> Latence moyenne : {vb['avg_latency_ms']} ms | FPS : {vb['avg_fps']} | Détections/img : {vb['avg_detections_per_frame']}")

    if args.data:
        data_yaml = Path(args.data)
        if not data_yaml.is_absolute():
            data_yaml = ROOT / data_yaml
        if data_yaml.is_file():
            print(f"[EVAL] Évaluation mAP sur {args.split} ({data_yaml})...")
            report["dataset_evaluation"] = evaluate_dataset(model, data_yaml, args.split, args.imgsz, device)
            de = report["dataset_evaluation"]
            print(f"  -> mAP@50 : {de['mAP50']} | mAP@50-95 : {de['mAP50_95']} | Precision : {de['precision']} | Recall : {de['recall']}")
        else:
            print(f"[ATTENTION] data.yaml introuvable : {data_yaml}")

    reports_dir = ROOT / "training" / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    out_file = reports_dir / f"eval_{model_path.stem}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    out_file.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[OK] Rapport sauvegardé : {out_file}")


if __name__ == "__main__":
    main()
