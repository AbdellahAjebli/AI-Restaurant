"""Trouve les tables d'une salle inconnue, sans zone dessinée ni réglage.

Deux modèles généralistes regardent quelques images de la vidéo :
- un modèle de segmentation COCO donne le contour des tables, les chaises et les personnes ;
- un modèle à vocabulaire ouvert repère ce qui ressemble à une table sans en être une
  (lampe, tableau, comptoir, canapé).

Rien n'est gardé d'une vidéo à l'autre : chaque lancement repart de zéro.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
SEGMENTER = "yolo26m-seg.pt"
SEGMENTER_FALLBACK = "yolo11m-seg.pt"  # versions d'Ultralytics antérieures à 8.4
DECOYS = "models/leurres.pt"

PERSON, CHAIR, COUCH, TABLE = 0, 56, 57, 60
WORK_WIDTH = 1280
MAX_SEATS = 8


@dataclass
class Table:
    polygon: np.ndarray  # contour convexe, en pixels de l'image de travail
    score: float
    views: list = field(default_factory=list)
    seats: int = 4


def _area(poly) -> float:
    return float(cv2.contourArea(np.float32(poly)))


def _overlap(a, b) -> float:
    """Part de la plus petite surface couverte par l'autre (contours convexes)."""
    inter, _ = cv2.intersectConvexConvex(np.float32(a), np.float32(b))
    return inter / max(1.0, min(_area(a), _area(b)))


def _iou(a, b) -> float:
    inter, _ = cv2.intersectConvexConvex(np.float32(a), np.float32(b))
    return inter / max(1.0, _area(a) + _area(b) - inter)


def table_top(mask: np.ndarray) -> np.ndarray | None:
    """Contour du plateau : le masque sans les pieds, simplifié en quadrilatère ou en ovale."""
    ys, xs = np.nonzero(mask)
    if len(xs) < 80:
        return None
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    crop = np.pad(mask[y0:y1, x0:x1].astype(np.uint8), 2)
    crop = crop[: _legs_start(crop)]
    # Les verres et les assiettes trouent le masque : on referme ces trous.
    gap = max(3, int(0.2 * (x1 - x0)))
    crop = cv2.morphologyEx(crop, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (gap, max(3, gap // 2))))
    # Un pied est étroit par rapport au plateau : une ouverture horizontale l'efface.
    kernel = np.ones((1, max(3, int(0.4 * (x1 - x0)))), np.uint8)
    top = cv2.morphologyEx(crop, cv2.MORPH_OPEN, kernel)
    if top.sum() < 0.35 * crop.sum():
        top = crop
    contours, _ = cv2.findContours(top, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    largest = max(cv2.contourArea(c) for c in contours)
    hull = cv2.convexHull(np.vstack([c for c in contours if cv2.contourArea(c) >= 0.25 * largest]))
    if cv2.contourArea(hull) < 60:
        return None
    outline = _simplify(hull)
    return np.float32(outline.reshape(-1, 2) + np.array([x0 - 2, y0 - 2]))


def _legs_start(mask: np.ndarray) -> int:
    """Ligne où le plateau laisse place au pied : la matière y devient brusquement étroite."""
    outer, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    solid = cv2.drawContours(np.zeros_like(mask), outer, -1, 1, -1)
    widths = solid.sum(axis=1)
    peak = int(np.argmax(widths[: max(3, int(0.6 * len(widths)))]))
    run = max(3, len(widths) // 25)
    narrow = 0
    for row in range(peak, len(widths)):
        narrow = narrow + 1 if widths[row] < 0.45 * widths[peak] else 0
        if narrow == run:
            return row - run + 1
    return len(widths)


def _simplify(hull: np.ndarray) -> np.ndarray:
    area = cv2.contourArea(hull)
    if len(hull) >= 5:
        ellipse = cv2.fitEllipse(hull)
        oval = cv2.ellipse2Poly(
            tuple(int(round(v)) for v in ellipse[0]),
            tuple(max(1, int(round(v / 2))) for v in ellipse[1]),
            int(round(ellipse[2])), 0, 360, 15,
        )
        if len(oval) >= 8:
            oval_fit = _iou(cv2.convexHull(oval), hull)
        else:
            oval_fit = 0.0
    else:
        oval_fit = 0.0
    quad = None
    perimeter = cv2.arcLength(hull, True)
    for step in range(1, 13):
        approx = cv2.approxPolyDP(hull, 0.01 * step * perimeter, True)
        if len(approx) <= 4:
            quad = approx if len(approx) == 4 else None
            break
    quad_fit = _iou(quad, hull) if quad is not None and cv2.isContourConvex(quad) else 0.0
    if oval_fit > 0.88 and oval_fit > quad_fit:
        return cv2.convexHull(oval)
    if quad_fit > 0.86:
        return quad
    return cv2.approxPolyDP(hull, 0.015 * perimeter, True) if area else hull


class TableFinder:
    def __init__(self):
        self.segmenter = None
        self.decoys = None

    def _load(self):
        if self.segmenter is None:
            try:
                self.segmenter = YOLO(SEGMENTER)
            except Exception:
                self.segmenter = YOLO(SEGMENTER_FALLBACK)
        if self.decoys is None and (ROOT / DECOYS).is_file():
            self.decoys = YOLO(str(ROOT / DECOYS))

    def look(self, frame, device="cpu"):
        """Une image : (plateaux avec leur note, chaises, personnes, zones interdites)."""
        self._load()
        options = dict(imgsz=WORK_WIDTH, device=device, verbose=False, retina_masks=True)
        result = self.segmenter.predict(
            frame, conf=0.15, iou=0.6, classes=[PERSON, CHAIR, COUCH, TABLE], **options
        )[0]
        tops, chairs, people = [], [], []
        if result.masks is not None:
            masks = result.masks.data.cpu().numpy() > 0.5
            for mask, cls, conf, box in zip(
                masks, result.boxes.cls.int().tolist(), result.boxes.conf.tolist(), result.boxes.xyxy.tolist()
            ):
                if cls == TABLE:
                    outline = table_top(mask)
                    if outline is not None and not _is_light(frame, mask):
                        tops.append((outline, conf))
                elif cls == PERSON and conf >= 0.3:
                    people.append(box)
                elif cls in (CHAIR, COUCH):
                    chairs.append(box)
        decoys = []
        if self.decoys is not None:
            found = self.decoys.predict(frame, conf=0.2, iou=0.6, agnostic_nms=True, **options)[0]
            if found.masks is not None:
                for points, cls, conf in zip(found.masks.xy, found.boxes.cls.int().tolist(), found.boxes.conf.tolist()):
                    if found.names[cls] in ("table", "chair", "person") or len(points) < 3:
                        continue
                    decoys.append((cv2.convexHull(np.float32(points)).reshape(-1, 2), conf))
        return tops, chairs, people, decoys

    def find(self, frames, device="cpu", progress=lambda done: True) -> list[dict]:
        """Tables vues de façon stable sur plusieurs images. Contours normalisés entre 0 et 1."""
        if not frames:
            return []
        frames = [self.fit(f) for f in frames]
        h, w = frames[0].shape[:2]
        looks = []
        for frame in frames:
            looks.append(self.look(frame, device))
            if not progress(len(looks)):  # analyse arrêtée pendant la recherche
                return []
        return self.combine(looks, w, h)

    @staticmethod
    def fit(frame):
        scale = min(1.0, WORK_WIDTH / frame.shape[1])
        if scale == 1:
            return frame
        return cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    def combine(self, looks, w, h) -> list[dict]:
        """Tables d'un même point de vue, à partir de plusieurs regards."""
        tables = self._merge(looks, w, h)
        self._count_seats(tables, looks)
        tables.sort(key=lambda t: (round(float(t.polygon[:, 1].mean()) / (0.12 * h)), float(t.polygon[:, 0].mean())))
        return [
            {
                "polygon": [
                    [round(float(min(max(x / w, 0), 1)), 4), round(float(min(max(y / h, 0), 1)), 4)]
                    for x, y in t.polygon
                ],
                "seats": t.seats,
                "score": round(float(t.score), 3),
            }
            for t in tables
        ]

    def _merge(self, looks, w, h) -> list[Table]:
        tables: list[Table] = []
        for index, (tops, chairs, people, decoys) in enumerate(looks):
            for outline, conf in sorted(tops, key=lambda t: -t[1]):
                size = _area(outline)
                if not 0.0008 * w * h <= size <= 0.35 * w * h:
                    continue
                if any(_iou(outline, d) > 0.5 and c > 0.6 * conf for d, c in decoys):
                    continue
                if conf < 0.5 and not _has_company(outline, chairs + people):
                    continue
                match = max(tables, key=lambda t: _iou(t.polygon, outline), default=None)
                if match is not None and _iou(match.polygon, outline) > 0.45:
                    match.views.append((index, outline, conf))
                    if conf > match.score:
                        match.polygon, match.score = outline, conf
                else:
                    tables.append(Table(outline, conf, [(index, outline, conf)]))
        needed = max(1, int(np.ceil(0.4 * len(looks))))
        kept: list[Table] = []
        for table in sorted(tables, key=lambda t: -t.score * len({v[0] for v in t.views})):
            seen = len({v[0] for v in table.views})
            if seen < needed or table.score < (0.2 if seen > 1 else 0.25):
                continue
            if any(_overlap(table.polygon, k.polygon) > 0.25 for k in kept):
                continue
            kept.append(table)
        return kept

    @staticmethod
    def _count_seats(tables, looks) -> None:
        """Chaises rattachées à la table la plus proche. Une estimation, corrigeable à la main."""
        best = [0] * len(tables)
        for _, chairs, _, _ in looks:
            counts = [0] * len(tables)
            for box in chairs:
                x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
                reach = 0.9 * max(box[2] - box[0], box[3] - box[1])
                near = [(-cv2.pointPolygonTest(t.polygon, (x, y), True), i) for i, t in enumerate(tables)]
                if near and min(near)[0] <= reach:
                    counts[min(near)[1]] += 1
            best = [max(a, b) for a, b in zip(best, counts)]
        for table, count in zip(tables, best):
            table.seats = 4 if count == 0 else int(min(MAX_SEATS, max(2, count)))


def _is_light(frame, mask) -> bool:
    """Une lampe allumée : une surface entièrement blanche, sans aucun détail."""
    pixels = frame[mask[: frame.shape[0], : frame.shape[1]]]
    return len(pixels) > 0 and float((pixels.min(axis=1) > 245).mean()) > 0.6


def _has_company(outline, boxes) -> bool:
    """Une table de restaurant a une chaise ou quelqu'un à côté d'elle."""
    x0, y0 = outline.min(0)
    x1, y1 = outline.max(0)
    mx, my = 0.35 * (x1 - x0), 0.6 * (y1 - y0)
    return any(b[0] < x1 + mx and b[2] > x0 - mx and b[1] < y1 + my and b[3] > y0 - my for b in boxes)
