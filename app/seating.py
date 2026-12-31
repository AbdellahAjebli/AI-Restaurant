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


def join_neighbours(boxes, seats, able) -> list:
    """Une seule table à l'écran, en partie cachée : les voisins de ceux qui y sont assis y sont aussi.

    `able` dit pour chaque personne si elle peut être assise (immobile, pas debout).
    """
    seats = list(seats)
    if len({seat for seat in seats if seat is not None}) != 1:
        return seats
    table = next(seat for seat in seats if seat is not None)

    def side_by_side(a, b) -> bool:
        wa, ha, wb, hb = a[2] - a[0], a[3] - a[1], b[2] - b[0], b[3] - b[1]
        return (
            0.6 < ha / hb < 1.6
            and 0.5 < wa / wb < 2.0
            and abs(a[3] - b[3]) < 0.25 * min(ha, hb)
            and abs(a[1] - b[1]) < 0.35 * min(ha, hb)
            and _box_iou(a, b) > 0.02
        )

    grown = True
    while grown:
        grown = False
        for i, box in enumerate(boxes):
            if seats[i] is None and able[i] and any(
                seat is not None and side_by_side(box, other) for other, seat in zip(boxes, seats)
            ):
                seats[i], grown = table, True
    return seats


def drop_doubles(people):
    """Enlève la boîte du buste quand la même personne a déjà une boîte entière.

    Les deux boîtes ont la même tête : même bord du haut, et l'une est dans l'autre.
    `people` est une liste de (boîte, numéro de suivi).
    """

    def bust_of(small, big) -> bool:
        w, h = small[2] - small[0], small[3] - small[1]
        big_w, big_h = big[2] - big[0], big[3] - big[1]
        if w <= 0 or h <= 0 or w * h >= big_w * big_h or w < 0.55 * big_w:
            return False
        inside = max(0.0, min(small[2], big[2]) - max(small[0], big[0])) * max(
            0.0, min(small[3], big[3]) - max(small[1], big[1])
        )
        return inside > 0.85 * w * h and abs(small[1] - big[1]) < 0.12 * h

    return [p for p in people if not any(bust_of(p[0], other[0]) for other in people if other is not p)]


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

    def update(self, boxes, now: float, ids=None) -> list[bool]:
        """Vrai pour chaque personne installée. Boîtes dans le repère de la salle, pour qu'un mouvement de caméra ne compte pas."""
        people = list(zip(boxes, ids if ids is not None else [None] * len(boxes)))
        # Le suivi des personnes ne renvoie souvent rien sur la toute première image.
        if self.first is None or not self.first[1] and now - self.first[0] < 2.0:
            self.first = (now if boxes else self.first[0] if self.first else now, people)
        while self.seen and now - self.seen[0][0] > self.memory:
            self.seen.popleft()
        earlier = [person for when, old in self.seen if now - when >= self.after for person in old]
        if now - self.first[0] < self.after:
            # Début du plan : ceux qui sont déjà là comptent tout de suite.
            earlier = self.first[1]
        self.seen.append((now, people))
        settled = []
        for box, tid in people:
            # Deux personnes qui se suivent passent au même endroit : on compare chacune à elle-même.
            own = [old for old, other in earlier if tid is not None and other == tid]
            settled.append(any(_box_iou(box, old) > 0.4 for old in own or [old for old, _ in earlier]))
        return settled


class HiddenGuests:
    """Un client caché par quelqu'un debout devant lui, souvent le serveur, est toujours à sa table."""

    def __init__(self, sure: float = 2.0, patience: float = 60.0):
        self.sure = sure  # secondes assis avant de pouvoir être considéré comme caché
        self.patience = patience
        self.seated: list[dict] = []

    def update(self, guests, passers, now: float) -> list[str]:
        """Tables des clients cachés. `guests` : (boîte, table, suivi) des assis, `passers` : (boîte, suivi) des autres."""
        free = list(guests)
        hidden, kept = [], []
        for old in self.seated:
            again = max(
                (g for g in free if g[1] == old["table"]), key=lambda g: _box_iou(g[0], old["box"]), default=None
            )
            if again is not None and _box_iou(again[0], old["box"]) > 0.3:
                free.remove(again)
                # À moitié caché, on n'en voit qu'un morceau : on garde sa boîte entière.
                partly = any(_covered(old["box"], box) > 0.25 for box, _ in passers)
                kept.append({**old, "box": old["box"] if partly else again[0], "id": again[2], "last": now})
                continue
            if now - old["last"] > self.patience:
                continue
            own = next((box for box, tid in passers if tid is not None and tid == old["id"]), None)
            if own is not None:
                if _box_iou(own, old["box"]) > 0.4 and now - old.get("covered", float("-inf")) <= 2.0:
                    # Il réapparaît à sa place, sans être encore reconnu comme installé.
                    hidden.append(old["table"])
                    kept.append(old)
                continue  # sinon il s'est levé
            covered = any(_covered(old["box"], box) > 0.25 for box, _ in passers)
            if not covered and now - old["last"] <= self.patience / 3:
                # Quelqu'un d'une autre table, plus près de la caméra, peut aussi le cacher.
                covered = any(
                    table != old["table"] and box[3] > old["box"][3] and _covered(old["box"], box) > 0.4
                    for box, table, _ in guests
                )
            if covered:
                old["covered"] = now
            # Une seconde de marge : la personne debout sort, puis le client réapparaît.
            if now - old.get("covered", float("-inf")) <= 1.0:
                if old["last"] - old["since"] >= self.sure:
                    hidden.append(old["table"])
                kept.append(old)
            elif now - old["last"] <= 1.0:
                kept.append(old)
        kept += [{"box": box, "table": table, "id": tid, "since": now, "last": now} for box, table, tid in free]
        self.seated = kept
        return hidden


def _covered(box, other) -> float:
    """Part de la boîte cachée par l'autre."""
    w = min(box[2], other[2]) - max(box[0], other[0])
    h = min(box[3], other[3]) - max(box[1], other[1])
    return max(0.0, w) * max(0.0, h) / max(1e-9, (box[2] - box[0]) * (box[3] - box[1]))


def _box_iou(a, b) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    return w * h / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h)
