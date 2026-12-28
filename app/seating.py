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


def table_of(box, polygons) -> int | None:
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
        if _gap(body, polygon) > 0.3 * w:
            continue
        distance = -cv2.pointPolygonTest(polygon, seat, True) / w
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
