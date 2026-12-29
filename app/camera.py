"""Suit les mouvements de la caméra, pour que les tables restent posées sur l'image.

- La caméra bouge : on mesure le déplacement du décor et on l'applique aux tables.
- Le plan change (montage) : on le signale, les tables de l'ancien plan ne valent plus.
"""

from __future__ import annotations

import cv2
import numpy as np

WIDTH = 480  # une petite image suffit pour mesurer le mouvement
IDENTITY = np.eye(3)


def small_gray(frame) -> np.ndarray:
    scale = WIDTH / frame.shape[1]
    size = (WIDTH, max(1, int(round(frame.shape[0] * scale))))
    return cv2.cvtColor(cv2.resize(frame, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)


def _square(matrix) -> np.ndarray:
    return np.vstack([matrix, [0, 0, 1]])


def _plausible(matrix) -> bool:
    """Un mouvement de caméra grossit ou tourne un peu l'image, il ne l'écrase pas."""
    size = np.linalg.svd(matrix[:2, :2], compute_uv=False)
    return bool(0.4 < size[1] and size[0] < 2.5 and size[0] / size[1] < 1.5)


def shift(matrix, shape) -> float:
    """Plus grand déplacement d'un coin de l'image, en part de la largeur."""
    h, w = shape[:2]
    corners = np.float64([[0, 0], [w, 0], [w, h], [0, h]])
    return float(np.linalg.norm(apply(matrix, corners) - corners, axis=1).max() / w)


def apply(matrix, points) -> np.ndarray:
    points = np.float64(points).reshape(-1, 2)
    return points @ matrix[:2, :2].T + matrix[:2, 2]


def register(a, b) -> np.ndarray | None:
    """Mouvement de l'image `a` vers `b` (petites images grises), ou None si ce n'est pas le même plan."""
    orb = cv2.ORB_create(1200, fastThreshold=8)
    ka, da = orb.detectAndCompute(a, None)
    kb, db = orb.detectAndCompute(b, None)
    if da is None or db is None or len(ka) < 20 or len(kb) < 20:
        return None
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da, db, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
    if len(good) < 20:
        return None
    src = np.float32([ka[m.queryIdx].pt for m in good])
    dst = np.float32([kb[m.trainIdx].pt for m in good])
    matrix, inliers = cv2.estimateAffine2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=3)
    if matrix is None or inliers.sum() < max(18, 0.3 * len(good)) or not _plausible(matrix):
        return None
    return _square(matrix)


def looks_alike(a, b) -> float:
    """Ressemblance de deux images très réduites, 1 si elles sont identiques."""
    ta, tb = (cv2.resize(i, (32, 18), interpolation=cv2.INTER_AREA).astype(np.float32).ravel() for i in (a, b))
    ta, tb = ta - ta.mean(), tb - tb.mean()
    return float(ta @ tb / max(1e-3, np.linalg.norm(ta) * np.linalg.norm(tb)))


def _between(flow) -> np.ndarray:
    """Mouvement entre deux images voisines, même quand peu de points sont d'accord."""
    if len(flow.before) < 6:
        return IDENTITY
    matrix, inliers = cv2.estimateAffinePartial2D(
        flow.before, flow.after, method=cv2.RANSAC, ransacReprojThreshold=1.5
    )
    if matrix is not None and inliers.sum() >= 6 and inliers.mean() > 0.25 and _plausible(matrix):
        return _square(matrix)
    return IDENTITY


class CameraMotion:
    def __init__(self):
        self.people = []  # boîtes normalisées à ignorer : les gens bougent, pas le décor
        self.reset()

    def reset(self) -> None:
        """Commence un plan."""
        self.previous = None
        self.flow = Flow.none()  # déplacement entre les deux dernières images
        self.base = IDENTITY.copy()
        self.matrix = IDENTITY.copy()  # du début du plan vers l'image courante
        self.moved = False
        self.lost = 0

    def _new_key(self, gray) -> None:
        self.base = self.matrix.copy()
        h, w = gray.shape
        scenery = np.full(gray.shape, 255, np.uint8)
        for x0, y0, x1, y1 in self.people:
            scenery[max(0, int(y0 * h)) : int(y1 * h) + 1, max(0, int(x0 * w)) : int(x1 * w) + 1] = 0
        if (scenery > 0).mean() < 0.25:
            scenery[:] = 255
        points = cv2.goodFeaturesToTrack(gray, 400, 0.005, 7, mask=scenery)
        self.origin = points if points is not None else np.empty((0, 1, 2), np.float32)
        self.points = self.origin.copy()

    def update(self, gray) -> bool:
        """Avance d'une image. Renvoie True si le plan vient de changer."""
        if self.previous is None or self.previous.shape != gray.shape:
            self.previous = gray
            self._new_key(gray)
            return False
        before, self.previous = self.previous, gray
        earlier, self.flow = self.matrix, Flow.none()
        alike = looks_alike(before, gray)
        started = len(self.points)
        if started:
            moved, ok, _ = cv2.calcOpticalFlowPyrLK(before, gray, self.points, None, winSize=(17, 17), maxLevel=3)
            back, ok_back, _ = cv2.calcOpticalFlowPyrLK(gray, before, moved, None, winSize=(17, 17), maxLevel=3)
            sure = (ok.ravel() == 1) & (ok_back.ravel() == 1)
            sure &= np.linalg.norm((back - self.points).reshape(-1, 2), axis=1) < 1.0
            self.flow = Flow(self.points[sure].reshape(-1, 2), moved[sure].reshape(-1, 2), IDENTITY)
            self.points, self.origin = moved[sure], self.origin[sure]
        followed = len(self.points) / started if started else 1.0
        if alike < 0.6 and followed < 0.5 or alike < 0.25:
            return True

        matrix = None
        if len(self.points) >= 12:
            matrix, inliers = cv2.estimateAffine2D(
                self.origin, self.points, method=cv2.RANSAC, ransacReprojThreshold=2
            )
            # Des gens qui bougent ne sont pas la caméra : la majorité du décor doit être d'accord.
            if matrix is not None and (inliers.mean() < 0.4 or not _plausible(matrix)):
                matrix = None
        if matrix is None:
            # Passage rapide ou foule : on se contente du mouvement depuis l'image d'avant.
            self.lost += 1
            self.flow.matrix = _between(self.flow)
            self.matrix = self.flow.matrix @ self.matrix
            self.moved = self.moved or shift(self.matrix, gray.shape) > 0.015
            self._new_key(gray)
            return False
        self.lost = 0
        step = _square(matrix)
        drift = shift(step, gray.shape)
        if drift < 0.004:  # caméra immobile : pas de tremblement
            self.matrix = self.base.copy()
        else:
            self.matrix = step @ self.base
        self.flow.matrix = self.matrix @ np.linalg.inv(earlier)
        if shift(self.matrix, gray.shape) > 0.015:
            self.moved = True
        if drift > 0.12 or len(self.points) < 120 and drift >= 0.004:
            self._new_key(gray)
        elif len(self.points) < 60:
            self._new_key(gray)
        return False


class Flow:
    """Déplacement du décor entre deux images : des points suivis et le mouvement d'ensemble."""

    def __init__(self, before, after, matrix):
        self.before, self.after, self.matrix = before, after, matrix

    @classmethod
    def none(cls):
        empty = np.empty((0, 2), np.float32)
        return cls(empty, empty, IDENTITY)

    def reverse(self):
        return Flow(self.after, self.before, np.linalg.inv(self.matrix))

    def move(self, polygon, shape) -> np.ndarray:
        """Déplace un contour normalisé avec le décor qui l'entoure.

        Quand la caméra avance, ce qui est proche bouge plus vite que le fond : on suit donc
        les points voisins de la table, pas seulement le mouvement d'ensemble.
        """
        size = np.float64([shape[1], shape[0]])
        outline = np.float64(polygon) * size
        overall = apply(self.matrix, outline)
        if len(self.before) >= 8:
            low, high = outline.min(0), outline.max(0)
            margin = np.maximum(0.35 * (high - low), 8)
            near = ((self.before > low - margin) & (self.before < high + margin)).all(axis=1)
            if near.sum() >= 8:
                local, inliers = cv2.estimateAffinePartial2D(
                    self.before[near], self.after[near], method=cv2.RANSAC, ransacReprojThreshold=1.0
                )
                if local is not None and inliers.mean() > 0.5 and _plausible(local):
                    moved = apply(local, outline)
                    # Un client qui bouge près de la table ne doit pas l'emporter avec lui.
                    if np.abs(moved - overall).max() < 0.02 * shape[1]:
                        return moved / size
        return overall / size


def warp(polygon, matrix, shape) -> np.ndarray:
    """Déplace un contour normalisé (0 à 1). `shape` est celle de la petite image."""
    size = np.float64([shape[1], shape[0]])
    return apply(matrix, np.float64(polygon) * size) / size


def inside(polygon) -> tuple[np.ndarray | None, float]:
    """Partie visible d'un contour normalisé, et la part de sa surface qu'elle représente."""
    outline = cv2.convexHull(np.float32(polygon)).reshape(-1, 2)
    area = cv2.contourArea(outline)
    if area <= 0:
        return None, 0.0
    frame = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
    seen, cut = cv2.intersectConvexConvex(outline, frame)
    if cut is None or seen <= 0:
        return None, 0.0
    return cv2.convexHull(cut).reshape(-1, 2), float(seen / area)
