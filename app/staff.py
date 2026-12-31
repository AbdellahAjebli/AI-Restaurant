"""Sépare les serveurs des clients, pour ne compter que les clients.

Deux indices par personne suivie :
- son apparence (tenue, tablier, plateau), jugée par un petit modèle de classification
  sur plusieurs images, pour qu'une seule erreur ne change pas le résultat ;
- son parcours : quelqu'un qui s'arrête à trois tables différentes est un serveur.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

STAFF_LABEL = "serveur"


def person_crop(frame, box, margin: float = 0.12):
    """Carré centré sur la personne. Doit rester identique à celui de l'entraînement."""
    x1, y1, x2, y2 = box
    side = max(1, int(round(max(x2 - x1, y2 - y1) * (1 + 2 * margin))))
    left = int(round((x1 + x2) / 2 - side / 2))
    top = int(round((y1 + y2) / 2 - side / 2))
    h, w = frame.shape[:2]
    ax, ay, bx, by = max(0, left), max(0, top), min(w, left + side), min(h, top + side)
    crop = np.full((side, side, 3), 114, np.uint8)
    if bx > ax and by > ay:
        crop[ay - top : by - top, ax - left : bx - left] = frame[ay:by, ax:bx]
    return crop


@dataclass
class _Track:
    last_seen: float
    last_scored: float = float("-inf")
    scores: deque = field(default_factory=lambda: deque(maxlen=15))
    staff: bool = False
    judged: int = 0  # images jugées depuis le début du suivi
    clear: int = 0  # dont celles où la tenue de serveur est très nette
    table: str | None = None
    table_since: float = 0.0
    visited: set = field(default_factory=set)
    time_at: dict = field(default_factory=dict)
    last_seat: float | None = None


class StaffFilter:
    def __init__(self, min_scores=3, score_every=0.4, stop_seconds=1.5, tables_for_staff=3, forget_after=30.0):
        self.min_scores = min_scores
        self.score_every = score_every
        self.stop_seconds = stop_seconds
        self.tables_for_staff = tables_for_staff
        self.forget_after = forget_after
        self.tracks: dict[int, _Track] = {}

    def _track(self, track_id: int, now: float) -> _Track:
        track = self.tracks.setdefault(track_id, _Track(now))
        track.last_seen = now
        return track

    def needs_score(self, track_id: int, now: float) -> bool:
        return now - self._track(track_id, now).last_scored >= self.score_every

    def add_score(self, track_id: int, staff_probability: float, threshold: float, now: float) -> None:
        track = self._track(track_id, now)
        track.last_scored = now
        track.scores.append(float(staff_probability))
        track.judged += 1
        track.clear += staff_probability >= 0.9
        if len(track.scores) >= self.min_scores:
            mean = sum(track.scores) / len(track.scores)
            # Il faut baisser nettement sous le seuil pour redevenir client : pas de clignotement.
            # De dos ou coupé par le bord, un serveur bien reconnu reste un serveur.
            known = track.staff and track.clear >= 8 and track.clear >= 0.7 * track.judged
            track.staff = known or mean >= (threshold - 0.1 if track.staff else threshold)

    def at_table(self, track_id: int, table_id: str | None, now: float) -> None:
        track = self._track(track_id, now)
        if table_id != track.table:
            track.table, track.table_since = table_id, now
        elif table_id is not None and now - track.table_since >= self.stop_seconds:
            track.visited.add(table_id)

    def sit(self, track_id: int, table_id: str | None, now: float) -> None:
        """Additionne le temps passé à chaque table, même si la détection saute un instant."""
        track = self._track(track_id, now)
        if table_id is not None and track.last_seat is not None:
            elapsed = min(1.0, now - track.last_seat)
            track.time_at[table_id] = track.time_at.get(table_id, 0.0) + elapsed
        track.last_seat = now

    def is_settled(self, track_id: int | None, sure: float = 0.9) -> bool:
        """Quelqu'un qui reste à une seule table est un client, même habillé comme un serveur.

        L'apparence trompe dans une salle sombre ou vue de haut. Plus elle est nette,
        plus il faut de temps pour la contredire.
        """
        track = self.tracks.get(track_id)
        if not track or not track.time_at or len(track.visited) >= self.tables_for_staff:
            return False
        look = sum(track.scores) / len(track.scores) if track.scores else 0.0
        return max(track.time_at.values()) >= (25.0 if look >= sure else 6.0)

    def is_staff(self, track_id: int | None) -> bool:
        track = self.tracks.get(track_id)
        return bool(track and (track.staff or len(track.visited) >= self.tables_for_staff))

    def look(self, track_id: int | None) -> float:
        """Ressemblance moyenne avec un serveur, 0 si la personne n'a pas encore été jugée."""
        track = self.tracks.get(track_id)
        return sum(track.scores) / len(track.scores) if track and track.scores else 0.0

    def seemed_staff(self, track_id: int | None) -> bool:
        """Vrai si la personne a eu l'air d'un serveur, au moins sur deux images nettes."""
        track = self.tracks.get(track_id)
        return bool(track and (track.clear >= 2 or self.look(track_id) >= 0.5))

    def is_pending(self, track_id: int | None) -> bool:
        """Vrai tant que l'apparence de la personne n'a pas été assez observée."""
        track = self.tracks.get(track_id)
        return bool(track and 0 < len(track.scores) < self.min_scores)

    def forget_old(self, now: float) -> None:
        for track_id in [i for i, t in self.tracks.items() if now - t.last_seen > self.forget_after]:
            del self.tracks[track_id]


def only_staff_at(table_box, people: list[tuple[tuple, bool]]) -> bool:
    """Vrai si des personnes touchent la table et qu'aucune n'est un client."""
    x1, y1, x2, y2 = table_box
    mx, my = 0.15 * (x2 - x1), 0.15 * (y2 - y1)
    near = [
        staff
        for (px1, py1, px2, py2), staff in people
        if px1 < x2 + mx and px2 > x1 - mx and py1 < y2 + my and py2 > y1 - my
    ]
    return bool(near) and all(near)
