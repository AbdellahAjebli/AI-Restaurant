"""Lit une vidéo courte une première fois avant de l'afficher.

On connaît ainsi d'avance les changements de plan et les mouvements de caméra, et chaque image
a ses tables au bon endroit dès le début. Une vidéo longue ou une caméra en direct est suivie
au fil de l'eau par `Rooms`.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import time

import cv2
import numpy as np

from app.camera import CameraMotion, Flow, small_gray
from app.rooms import FIRST_LOOKS, Rooms

LONGEST = 180.0  # secondes de vidéo
READ_BUDGET = 40.0  # secondes accordées à la lecture
LOOK_BUDGET = 35.0  # secondes accordées à la recherche des tables
LOOK_GAP = 0.7  # secondes de vidéo entre deux regards quand la caméra bouge


@dataclass
class Step:
    flow: Flow
    matrix: np.ndarray
    moved: bool
    opening: np.ndarray | None  # petite image, seulement au début d'un plan


@dataclass
class Shot:
    start: int
    end: int
    moved: bool


class Plan:
    """Tables de chaque image de la vidéo."""

    def __init__(self, steps, shots, tables, stride):
        self.steps, self.shots, self.tables, self.stride = steps, shots, tables, stride

    def index(self, frame_number) -> int:
        return max(0, min(len(self.tables) - 1, frame_number // self.stride))

    def shot(self, index) -> int:
        return next((i for i, s in enumerate(self.shots) if s.start <= index <= s.end), len(self.shots) - 1)

    def correct(self, frame_number, edited) -> None:
        """Applique une correction à la main à tout le plan affiché."""
        here = self.index(frame_number)
        shot = self.shots[self.shot(here)]
        old = {t.id for t, _ in self.tables[here]}
        for order in (range(here, shot.end + 1), range(here - 1, shot.start - 1, -1)):
            tables = [(t, np.float64(t.polygon)) for t in edited]
            for i in order:
                if shot.moved and i != here:
                    step = self.steps[i] if i > here else self.steps[i + 1]
                    flow = step.flow if i > here else step.flow.reverse()
                    tables = [(t, flow.move(p, self.steps[shot.start].opening.shape)) for t, p in tables]
                kept = [row for row in self.tables[i] if row[0].id not in old]
                self.tables[i] = kept + Rooms.on_screen([(t, p.tolist()) for t, p in tables], shot.moved)


def read_ahead(path, progress) -> tuple[list[Step], int] | None:
    """Mouvements de caméra et changements de plan de toute la vidéo, ou None si elle est trop longue."""
    cap = cv2.VideoCapture(str(path))
    fps, count = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not 1 <= fps <= 240 or count < 2 or count / fps > LONGEST:
        cap.release()
        return None
    stride = max(1, round(fps / 25))
    camera, steps, number, began = CameraMotion(), [], 0, time.perf_counter()
    try:
        while cap.grab():
            if number % stride == 0:
                ok, frame = cap.retrieve()
                if not ok or frame is None:
                    break
                gray = small_gray(frame)
                opening = gray if not steps else None
                if camera.update(gray):
                    camera.reset()
                    camera.update(gray)
                    opening = gray
                steps.append(Step(camera.flow, camera.matrix, camera.moved, opening))
                if len(steps) % 25 == 0:
                    if not progress(number / count):
                        return None
                    spent = time.perf_counter() - began
                    if spent > 5 and spent * count / number > READ_BUDGET:
                        return None
            number += 1
    finally:
        cap.release()
    return (steps, stride) if steps else None


def find_shots(steps) -> list[Shot]:
    starts = [i for i, s in enumerate(steps) if s.opening is not None] + [len(steps)]
    return [Shot(a, b - 1, steps[b - 1].moved) for a, b in zip(starts, starts[1:])]


def choose_looks(shots, per_second, allowed) -> dict[int, int]:
    """Images à regarder, réparties entre les plans : {image: numéro du plan}."""
    wanted = []
    for shot in shots:
        length = shot.end - shot.start + 1
        if shot.moved:
            wanted.append(max(2, int(np.ceil(length / per_second / LOOK_GAP))))
        else:
            wanted.append(min(FIRST_LOOKS, max(1, int(length / per_second / 0.4))))
    share = min(1.0, allowed / sum(wanted))
    chosen = {}
    for number, (shot, n) in enumerate(zip(shots, wanted)):
        n = max(1, int(round(n * share)))
        length = shot.end - shot.start + 1
        for i in range(n):
            # Caméra mobile : dès la première image. Plan fixe : images bien réparties.
            place = i / n if shot.moved else (i + 0.5) / n
            chosen[shot.start + int(length * place)] = number
    return chosen


def make_plan(path, finder, device, progress=lambda part: True) -> Plan | None:
    """`progress` reçoit l'avancement entre 0 et 1 et renvoie False pour arrêter."""
    read = read_ahead(path, lambda part: progress(0.3 * part))
    if read is None:
        return None
    steps, stride = read
    shots = find_shots(steps)
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    looks: dict[int, tuple] = {}
    try:
        # Un premier regard mesure la vitesse de l'ordinateur.
        ok, frame = cap.read()
        if not ok:
            return None
        finder.look(np.zeros_like(frame), device)
        began = time.perf_counter()
        finder.look(frame, device)
        each = max(0.02, time.perf_counter() - began)
        chosen = choose_looks(shots, fps / stride, max(len(shots), min(120, LOOK_BUDGET / each)))
        cap.release()
        cap = cv2.VideoCapture(str(path))
        number, last = 0, max(chosen) * stride
        while number <= last and cap.grab():
            if number % stride == 0 and number // stride in chosen:
                ok, frame = cap.retrieve()
                if ok:
                    looks[number // stride] = finder.look(finder.fit(frame), device)
                    size = finder.fit(frame).shape
                if not progress(0.3 + 0.7 * len(looks) / len(chosen)):
                    return None
            number += 1
    finally:
        cap.release()

    fixed = {}
    for i, shot in enumerate(shots):
        if not shot.moved:
            mine = [looks[n] for n, s in chosen.items() if s == i and n in looks]
            fixed[shot.start] = (finder.combine(mine, size[1], size[0]) if mine else [], len(mine))

    rooms, tables = Rooms(), []
    for i, step in enumerate(steps):
        if step.opening is not None:
            rooms.enter(step.opening)
            if i in fixed and (not rooms.current.tables or len(fixed[i][0]) > len(rooms.current.tables)):
                rooms.fill(*fixed[i])
        else:
            rooms.advance(step.flow, step.matrix, step.moved)
        if i in looks and i not in fixed and shots[chosen[i]].moved:
            rooms.learn(rooms.begin_look(), finder.combine([looks[i]], size[1], size[0]))
        tables.append([(replace(t), p) for t, p in rooms.visible()])
    return Plan(steps, shots, tables, stride)
