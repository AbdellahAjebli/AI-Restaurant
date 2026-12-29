"""Compte les personnes assises à chaque table, à partir des boîtes de personnes."""

from __future__ import annotations

from collections import deque

import cv2
import numpy as np

STANDING_RATIO = 2.9  # hauteur / largeur : au-delà, la personne est debout


def _gap(rect, polygon) -> float:
    """Distance en pixels entre un rectangle et un contour convexe, 0 s'ils se touchent."""
    x0, y0, x1, y1 = rect
    corners = np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    if cv2.intersectConvexConvex(corners, polygon)[0] > 0:
        return 0.0
    to_table = max(cv2.pointPolygonTest(polygon, (float(x), float(y)), True) for x, y in corners)
    to_person = max(cv2.pointPolygonTest(corners, (float(x), float(y)), True) for x, y in polygon)
    return max(0.0, -max(to_table, to_person))


def table_of(box, polygons, frame_width=float("inf")) -> int | None:
    """Indice de la table où la personne est assise, ou None (debout, de passage, trop loin)."""
    x0, y0, x1, y1 = box
    w, h = max(1.0, x1 - x0), max(1.0, y1 - y0)
    if h / w > STANDING_RATIO:
        return None
    body = (x0 + 0.08 * w, y0 + 0.3 * h, x1 - 0.08 * w, y1)
    seat = (float(x0 + x1) / 2, float(y0 + 0.5 * h))
    best = None
    for index, polygon in enumerate(polygons):
        left, top = polygon.min(0)
        right, bottom = polygon.max(0)
        # Une personne beaucoup plus grande que la table est devant la caméra, pas à cette table.
        if h > 3.2 * max(right - left, 1.5 * (bottom - top)):
            continue
        # Pieds bien plus bas ou bien plus haut que la table : elle est devant ou derrière.
        if y1 > bottom + 0.85 * h or y1 < top - 0.15 * h:
            continue
        # Grande table de près : les plats et les bras en cachent les bords, on est moins strict.
        reach = 0.9 if right - left > 0.35 * frame_width else 0.3
        if _gap(body, polygon) > reach * w:
            continue
        distance = -cv2.pointPolygonTest(polygon, seat, True) / w
        # Une table à hauteur de la tête est derrière la personne, pas devant elle.
        distance += 2 * max(0.0, y0 + 0.4 * h - float(polygon[:, 1].mean())) / h
        if best is None or distance < best[0]:
            best = (distance, index)
    return best[1] if best else None


class GuestCounter:
    """Lisse le nombre de clients d'une table : une détection ratée ne fait pas partir quelqu'un."""

    def __init__(self, window: float = 3.0):
        self.window = window
        self.samples: dict[str, deque] = {}

    def update(self, table_id: str, count: int, now: float) -> int:
        samples = self.samples.setdefault(table_id, deque())
        samples.append((now, count))
        while samples and now - samples[0][0] > self.window:
            samples.popleft()
        counts = sorted(c for _, c in samples)
        return counts[int(0.7 * (len(counts) - 1))]


class Stillness:
    """Quelqu'un qui passe n'est pas un client : il faut l'avoir vu au même endroit un peu avant."""

    def __init__(self, after: float = 1.2, memory: float = 3.5):
        self.after = after
        self.memory = memory
        self.seen: deque = deque()
        self.first: tuple | None = None

    def just_started(self, now: float) -> bool:
        return self.first is None or now - self.first[0] < 3.0

    def update(self, boxes, now: float) -> list[bool]:
        """Vrai pour chaque personne installée. Boîtes dans le repère de la salle, pour qu'un mouvement de caméra ne compte pas."""
        # Le suivi des personnes ne renvoie souvent rien sur la toute première image.
        if self.first is None or not self.first[1] and now - self.first[0] < 2.0:
            self.first = (now if boxes else self.first[0] if self.first else now, list(boxes))
        while self.seen and now - self.seen[0][0] > self.memory:
            self.seen.popleft()
        earlier = [box for when, old in self.seen if now - when >= self.after for box in old]
        if now - self.first[0] < self.after:
            # Début du plan : ceux qui sont déjà là comptent tout de suite.
            earlier = self.first[1]
        self.seen.append((now, list(boxes)))
        return [any(_box_iou(box, old) > 0.4 for old in earlier) for box in boxes]


def _box_iou(a, b) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    return w * h / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h)
