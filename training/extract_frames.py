"""Extrait des images variées depuis des vidéos de restaurant pour l'annotation YOLO.

Exemples d'utilisation :
    python training/extract_frames.py
    python training/extract_frames.py --input data/restaurant.mp4 --interval 1.0
    python training/extract_frames.py --input data/ --output datasets/raw_images --interval 1.5 --min-diff 4.0
"""

from __future__ import annotations

import argparse
from pathlib import Path
import cv2
import numpy as np

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
ROOT = Path(__file__).resolve().parents[1]


def mean_gray_diff(img_a: np.ndarray, img_b: np.ndarray) -> float:
    small_a = cv2.resize(cv2.cvtColor(img_a, cv2.COLOR_BGR2GRAY), (160, 90))
    small_b = cv2.resize(cv2.cvtColor(img_b, cv2.COLOR_BGR2GRAY), (160, 90))
    return float(np.mean(cv2.absdiff(small_a, small_b)))


def collect_videos(input_path: Path) -> list[Path]:
    if input_path.is_file():
        return [input_path]
    if input_path.is_dir():
        return sorted(
            p for p in input_path.iterdir()
            if p.is_file() and p.suffix.lower() in VIDEO_EXTS
        )
    return []


def extract_from_video(
    video_path: Path,
    output_dir: Path,
    interval_sec: float,
    min_diff: float,
    max_width: int,
    jpeg_quality: int,
) -> tuple[int, int]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"[ERREUR] Impossible d'ouvrir : {video_path}")
        return 0, 0

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = total_frames / fps if fps > 0 else 0
    step = max(1, int(round(fps * interval_sec)))

    saved = 0
    skipped = 0
    last_saved: np.ndarray | None = None
    frame_idx = 0

    print(f"[VIDEO] {video_path.name} ({duration:.1f}s, {fps:.1f} FPS, step={step} frames)")

    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        if frame_idx % step == 0:
            if last_saved is not None and min_diff > 0:
                diff = mean_gray_diff(last_saved, frame)
                if diff < min_diff:
                    skipped += 1
                    frame_idx += 1
                    continue

            out_img = frame
            if max_width > 0 and frame.shape[1] > max_width:
                scale = max_width / float(frame.shape[1])
                new_h = int(round(frame.shape[0] * scale))
                out_img = cv2.resize(frame, (max_width, new_h), interpolation=cv2.INTER_AREA)

            out_name = f"{video_path.stem}_f{frame_idx:06d}.jpg"
            cv2.imwrite(
                str(output_dir / out_name),
                out_img,
                [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality],
            )
            last_saved = frame.copy()
            saved += 1
        frame_idx += 1

    cap.release()
    print(f"  -> {saved} image(s) enregistrée(s), {skipped} doublon(s) ignoré(s).")
    return saved, skipped


def main() -> None:
    parser = argparse.ArgumentParser(description="Extraction d'images variées depuis des vidéos pour YOLO11.")
    parser.add_argument("--input", default=str(ROOT / "data"), help="Fichier vidéo ou dossier contenant les vidéos.")
    parser.add_argument("--output", default=str(ROOT / "datasets" / "raw_images"), help="Dossier de sortie des images.")
    parser.add_argument("--interval", type=float, default=1.5, help="Intervalle entre deux captures en secondes.")
    parser.add_argument("--min-diff", type=float, default=2.5, help="Différence visuelle min (0 pour désactiver).")
    parser.add_argument("--max-width", type=int, default=1280, help="Largeur maximale en pixels (0 = taille originale).")
    parser.add_argument("--quality", type=int, default=92, help="Qualité JPEG (1-100).")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    videos = collect_videos(input_path)
    if not videos:
        print(f"[ERREUR] Aucune vidéo trouvée dans : {input_path}")
        raise SystemExit(1)

    total_saved = 0
    total_skipped = 0
    for vid in videos:
        s, k = extract_from_video(vid, output_dir, args.interval, args.min_diff, args.max_width, args.quality)
        total_saved += s
        total_skipped += k

    print("\n=== RÉSUMÉ ===")
    print(f"Vidéos traitées : {len(videos)}")
    print(f"Total images    : {total_saved}")
    print(f"Doublons ignorés: {total_skipped}")
    print(f"Dossier sortie  : {output_dir.resolve()}")


if __name__ == "__main__":
    main()
