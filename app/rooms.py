"""Garde les tables de chaque plan de la vidéo à jour, même quand la caméra bouge.

Un plan est une suite d'images sans coupure. Si la caméra ne bouge pas, les tables gardent leur
place. Si elle bouge, chaque table suit le décor qui l'entoure d'une image à l'autre.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import cv2
import numpy as np

from app.camera import IDENTITY, CameraMotion, inside, looks_alike, register, shift, small_gray, warp

FIRST_LOOKS = 5  # un plan fixe n'est plus regardé après ce nombre d'images
FORGET_AFTER = 3  # regards de suite sans revoir une table avant de l'oublier
MIN_VISIBLE = 0.3  # part de la table qui doit être à l'écran


def _iou(a, b) -> float:
    a, b = np.float32(a), np.float32(b)
    common = cv2.intersectConvexConvex(a, b)[0]
    return common / max(1e-9, cv2.contourArea(a) + cv2.contourArea(b) - common)


def _cover(a, b) -> float:
    a, b = np.float32(a), np.float32(b)
    return cv2.intersectConvexConvex(a, b)[0] / max(1e-9, min(cv2.contourArea(a), cv2.contourArea(b)))


@dataclass
class RoomTable:
    id: str
    name: str
    polygon: list  # contour normalisé dans l'image courante
    seats: int
    hits: int = 1
    misses: int = 0
    shown: bool = True
    manual: bool = False


@dataclass
class Room:
    image: np.ndarray  # première image du plan, petite et grise
    tables: list = field(default_factory=list)
    looks: int = 0
    moved: bool = False
    opening: list = field(default_factory=list)  # tables vues sur la première image


class Rooms:
    def __init__(self):
        self.camera = CameraMotion()
        self.rooms: list[Room] = []
        self.current: Room | None = None
        self.numbers = 0
        self.trail: list = []  # déplacements depuis le début du regard en cours
        self.visit = 0  # change à chaque entrée dans un plan

    @property
    def shape(self):
        return self.current.image.shape

    def follow(self, frame) -> bool:
        """À appeler à chaque image. Renvoie True si un nouveau plan commence."""
        gray = small_gray(frame)
        if self.current is None or self.camera.update(gray):
            self.enter(gray)
            return True
        self.advance(self.camera.flow, self.camera.matrix, self.camera.moved)
        return False

    def advance(self, flow, matrix, moved) -> None:
        """Déplace les tables d'une image."""
        room = self.current
        if moved and not room.moved:
            # La caméra vient de partir : les tables rattrapent le chemin déjà fait.
            room.moved = True
            for table in room.tables:
                table.polygon = warp(table.polygon, matrix, self.shape).tolist()
        elif room.moved:
            for table in room.tables:
                table.polygon = flow.move(table.polygon, self.shape).tolist()
        self.trail.append(flow)

    def restart(self, frame) -> bool:
        """La vidéo repart du début. Renvoie False si c'est toujours le même plan fixe."""
        gray = small_gray(frame)
        first, before = self.rooms[0], self.current
        if first.image.shape == gray.shape and looks_alike(first.image, gray) > 0.97:
            self._reenter(first, IDENTITY, gray)
        else:
            self.enter(gray)
        return self.current is not before or self.current.moved

    def enter(self, gray) -> None:
        """Entre dans un plan : un ancien si l'image y ressemble, sinon un nouveau."""
        for room in reversed(self.rooms):
            matrix = register(room.image, gray) if room.image.shape == gray.shape else None
            if matrix is not None:
                self._reenter(room, matrix if shift(matrix, gray.shape) > 0.004 else IDENTITY, gray)
                return
        self.current = Room(gray)
        self.rooms = [*self.rooms[-19:], self.current]
        self._start(gray)

    def _reenter(self, room, matrix, gray) -> None:
        if room.moved:
            room.tables = [replace(t, polygon=list(t.polygon)) for t in room.opening]
        for table in room.tables:
            table.misses = 0
            if matrix is not IDENTITY:
                table.polygon = warp(table.polygon, matrix, gray.shape).tolist()
        for table in room.opening:
            if matrix is not IDENTITY:
                table.polygon = warp(table.polygon, matrix, gray.shape).tolist()
        room.image = gray
        self.current = room
        self._start(gray)

    def _start(self, gray) -> None:
        self.visit += 1
        self.trail = []
        self.camera.reset()
        self.camera.update(gray)

    def begin_look(self) -> int:
        """Un regard commence sur l'image courante. Il finira quelques images plus tard."""
        self.trail = []
        return self.visit

    def wants_look(self) -> bool:
        """Une caméra qui bouge découvre de nouvelles tables : il faut continuer à regarder."""
        if self.current is None:
            return False
        return self.camera.moved or self.current.looks < FIRST_LOOKS or not any(t.shown for t in self.current.tables)

    def new_table(self, polygon, seats, shown=True) -> RoomTable:
        self.numbers += 1
        return RoomTable(f"T{self.numbers}", f"Table {self.numbers:02d}", polygon, int(seats), shown=shown)

    def fill(self, found, looks) -> None:
        """Résultat de la recherche complète, au début d'un plan."""
        self.current.tables = [self.new_table(t["polygon"], t["seats"]) for t in found]
        self.current.opening = [replace(t) for t in self.current.tables]
        self.current.looks = looks

    def learn(self, visit, found) -> None:
        """Ajoute un regard, fait sur l'image où `begin_look` a été appelé."""
        if visit != self.visit:
            return  # le plan a changé pendant ce temps
        room = self.current
        first = room.looks == 0
        room.looks += 1
        placed = []
        for table in room.tables:
            seen, part = inside(table.polygon)
            if part >= MIN_VISIBLE:
                placed.append((table, seen))
        taken = set()
        for guess in sorted(found, key=lambda t: -t["score"]):
            outline = guess["polygon"]
            if first:
                start = outline
            if room.moved:
                for flow in self.trail:
                    outline = flow.move(outline, self.shape)
            outline = cv2.convexHull(np.float32(outline)).reshape(-1, 2)
            scores = [(_iou(outline, seen), i) for i, (_, seen) in enumerate(placed) if i not in taken]
            fit, index = max(scores, default=(0.0, -1))
            if fit > 0.25:
                taken.add(index)
                table = placed[index][0]
                table.hits += 1
                table.misses = 0
                table.shown = table.shown or table.hits >= 2
                if table.manual:
                    continue
                table.seats = max(table.seats, guess["seats"]) if guess["seats"] != 4 else table.seats
                if room.moved or fit < 0.6:  # plan fixe : garder le contour évite qu'il tremble
                    table.polygon = outline.tolist()
            elif not any(_cover(outline, seen) > 0.3 for _, seen in placed):
                table = self.new_table(outline.tolist(), guess["seats"], first or guess["score"] >= (0.4 if room.moved else 0.6))
                room.tables.append(table)
                placed.append((table, outline))
                taken.add(len(placed) - 1)
                if first:
                    room.opening.append(replace(table, polygon=start))
        for index, (table, _) in enumerate(placed):
            if index not in taken and not table.manual:
                table.misses += 1
        # Une table déjà bien connue peut être cachée un moment par quelqu'un.
        # Caméra en mouvement : mieux vaut l'oublier vite que la laisser flotter au mauvais endroit.
        room.tables = [
            t for t in room.tables if t.misses < (2 if room.moved else FORGET_AFTER + min(5, t.hits - 1))
        ]

    def visible(self) -> list[tuple[RoomTable, list]]:
        """Tables à l'écran avec leur contour dans l'image courante."""
        if self.current is None:
            return []
        return self.on_screen([(t, t.polygon) for t in self.current.tables if t.shown], self.current.moved)

    @staticmethod
    def on_screen(tables, moved) -> list[tuple[RoomTable, list]]:
        """Coupe les contours au bord de l'image et retire ce qui en est sorti."""
        if not moved:
            return list(tables)
        out = []
        for table, polygon in tables:
            seen, part = inside(polygon)
            if part >= MIN_VISIBLE:
                out.append((table, [[round(float(x), 4), round(float(y), 4)] for x, y in seen]))
        return out

    @staticmethod
    def edited(tables) -> list[RoomTable]:
        return [RoomTable(t["id"], t["name"], t["polygon"], t["seats"], hits=5, manual=True) for t in tables]

    def correct(self, tables) -> None:
        """Remplace les tables visibles par celles corrigées à la main."""
        on_screen = {t.id for t, _ in self.visible()}
        kept = [t for t in self.current.tables if t.id not in on_screen]
        edited = self.edited(tables)
        for t in tables:
            digits = "".join(c for c in t["id"] if c.isdigit())
            self.numbers = max(self.numbers, int(digits or 0))
        self.current.tables = kept + edited
