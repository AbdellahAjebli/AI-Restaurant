"""Identité stable des tables pour le mode `table_states`.

La caméra est fixe et les tables ne bougent pas : une table est donc reconnue à sa
position, pas au numéro donné par un tracker d'objets. Une table masquée puis
redétectée au même endroit garde son numéro et ne crée pas de nouvelle visite.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field

import cv2
import numpy as np

STATES = ("free", "occupied", "dirty")


def iou(a, b) -> float:
    ix = min(a[2], b[2]) - max(a[0], b[0])
    iy = min(a[3], b[3]) - max(a[1], b[1])
    if ix <= 0 or iy <= 0:
        return 0.0
    inter = ix * iy
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter)


@dataclass
class TableSlot:
    id: str
    name: str
    box: tuple[float, float, float, float]
    last_seen: float
    is_zone: bool = False
    hits: int = 0
    idle_state: str = "free"
    staff_since: float | None = None
    staff_seen: float = float("-inf")
    votes: deque = field(default_factory=lambda: deque(maxlen=7))

    @property
    def state(self) -> str:
        """État majoritaire récent, l'observation la plus récente départage les égalités."""
        counts = Counter(self.votes)
        best = max(counts.values())
        return next(s for s in reversed(self.votes) if counts[s] == best)


class TableRegistry:
    """Associe chaque détection (coordonnées normalisées 0-1) à une table persistante."""

    def __init__(self, iou_threshold: float = 0.3, min_hits: int = 3):
        self.iou_threshold = iou_threshold
        self.min_hits = min_hits
        self.slots: dict[str, TableSlot] = {}
        self._zones: list[dict] = []
        self._next_auto = 1

    def set_zones(self, zones: list[dict]) -> bool:
        """Applique les zones dessinées. Renvoie True si elles ont changé (tables remises à zéro)."""
        zones = [z for z in zones if len(z.get("polygon", [])) >= 3]
        if zones == self._zones:
            return False
        self._zones = zones
        self.slots.clear()
        self._next_auto = 1
        return True

    def clear_votes(self) -> None:
        """À appeler quand la vidéo reboucle : les positions restent valables, pas les états."""
        for slot in self.slots.values():
            slot.votes.clear()
            slot.hits = 0

    def _zone_for(self, box) -> dict | None:
        center = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
        for zone in self._zones:
            if zone["id"] in self.slots:
                continue
            polygon = np.array(zone["polygon"], np.float32)
            if cv2.pointPolygonTest(polygon, center, False) >= 0:
                return zone
        return None

    def state_with_staff(self, box, now: float, hold: float = 5.0) -> str:
        """État d'une table où l'on ne voit que des serveurs : celui d'avant leur arrivée.

        Une table occupée le reste pendant `hold` secondes, car un serveur peut cacher les
        clients. Au-delà, il n'y a personne d'autre que lui : elle reprend son état sans client.
        """
        slot = max(self.slots.values(), key=lambda s: iou(box, s.box), default=None)
        if slot is None or iou(box, slot.box) < self.iou_threshold:
            return "free"
        if slot.staff_since is None or now - slot.staff_seen > 1.0:
            slot.staff_since = now
        slot.staff_seen = now
        if slot.votes and slot.state == "occupied" and now - slot.staff_since < hold:
            return "occupied"
        return slot.idle_state

    def update(self, detections: list[tuple[tuple, str, float]], now: float) -> dict[str, float]:
        """Enregistre les détections (box, état, confiance). Renvoie {id de table: confiance}."""
        detections = sorted(detections, key=lambda d: -d[2])
        pairs = sorted(
            (
                (iou(det[0], slot.box), index, slot.id)
                for index, det in enumerate(detections)
                for slot in self.slots.values()
            ),
            reverse=True,
        )
        matched: dict[int, str] = {}
        for score, index, slot_id in pairs:
            if score < self.iou_threshold:
                break
            if index not in matched and slot_id not in matched.values():
                matched[index] = slot_id

        seen: dict[str, float] = {}
        for index, (box, state, confidence) in enumerate(detections):
            slot_id = matched.get(index)
            if slot_id is None:
                slot = self._new_slot(box, now)
            else:
                slot = self.slots[slot_id]
                # Lissage : la position suit lentement la détection sans sauter.
                slot.box = tuple(0.8 * old + 0.2 * new for old, new in zip(slot.box, box))
            slot.last_seen = now
            slot.hits += 1
            slot.votes.append(state)
            if state != "occupied":
                slot.idle_state = state
            seen[slot.id] = confidence

        # Une apparition trop brève est du bruit : elle ne devient pas une table.
        for slot_id in [s.id for s in self.slots.values() if s.id not in seen and 0 < s.hits < self.min_hits]:
            del self.slots[slot_id]
        return seen

    def _new_slot(self, box, now: float) -> TableSlot:
        zone = self._zone_for(box)
        if zone is not None:
            slot = TableSlot(zone["id"], zone["name"], tuple(box), now, is_zone=True)
        else:
            used = {s.id for s in self.slots.values()}
            while f"AUTO-{self._next_auto}" in used:
                self._next_auto += 1
            number = self._next_auto
            slot = TableSlot(f"AUTO-{number}", f"Table auto {number}", tuple(box), now)
        self.slots[slot.id] = slot
        return slot

    def confirmed(self, now: float, lost_after: float) -> list[TableSlot]:
        """Tables visibles, ou masquées depuis moins de `lost_after` secondes."""
        return [
            s
            for s in self.slots.values()
            if s.votes and s.hits >= self.min_hits and now - s.last_seen <= lost_after
        ]
