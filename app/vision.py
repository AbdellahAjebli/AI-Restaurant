from collections import deque
import json
from concurrent.futures import ThreadPoolExecutor
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from app import database
from app.autotables import TableFinder
from app.camera import looks_alike, register, shift, small_gray, warp
from app.rooms import Rooms
from app.scout import make_plan
from app.seating import STANDING_RATIO, GuestCounter, HiddenGuests, Stillness, drop_doubles, join_neighbours, table_of
from app.staff import STAFF_LABEL, StaffFilter, only_staff_at, person_crop
from app.table_tracker import TableRegistry

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config.json"

DEFAULT_CONFIG = {
    "model": "yolo11n.pt",
    "model_mode": "auto",
    "auto_ready": True,
    "device": "auto",
    "confidence": 0.35,
    "imgsz": 640,
    "loop_video": True,
    "anchor": "bottom",
    "min_presence_seconds": 2.5,
    "exit_grace_seconds": 2.5,
    "lost_table_seconds": 20.0,
    "ignore_staff": True,
    "staff_model": "models/personnel.pt",
    "staff_threshold": 0.5,
    "person_model": "yolo11n.pt",
    "heatmap_alpha": 0.65,
    "heatmap_blur": 51,
    "state_classes": {
        "free": ["table_libre", "libre", "free", "empty"],
        "occupied": ["table_occupee", "occupee", "occupied", "busy"],
        "dirty": ["table_sale", "sale", "dirty", "a_nettoyer", "cleanup"],
    },
    "tables": [],
}


# Réglages du mode automatique : les mêmes pour toutes les salles.
AUTO_PEOPLE_MODELS = ("yolo26s.pt", "yolo11s.pt")
AUTO_PEOPLE_SIZE = 960
AUTO_PEOPLE_CONF = 0.3
AUTO_LOOKS = 5
AUTO_LOOK_EVERY = 1.0  # secondes entre deux regards quand la caméra bouge ou que le plan est nouveau
AUTO_EXIT_GRACE = 6.0
AUTO_STAFF_LOOK = 0.8
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


class StillImage:
    """Une photo lue comme une caméra immobile."""

    def __init__(self, path):
        self.image = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)

    def isOpened(self):
        return self.image is not None

    def read(self):
        time.sleep(0.2)
        return True, self.image.copy()

    def grab(self):
        return True

    def get(self, _prop):
        return 0.0

    def set(self, _prop, _value):
        return True

    def release(self):
        pass


def _safe_blur_kernel(val):
    k = max(3, int(val or 51))
    return k if k % 2 == 1 else k + 1


def _resolve_device(choice):
    c = str(choice or "auto").strip().lower()
    if c == "auto":
        return "0" if torch.cuda.is_available() else "cpu"
    return c


class Vision:
    def __init__(self):
        self.lock = threading.RLock()
        self.cfg = self._load_config()
        self.model = None
        self.loaded_model_name = None
        self.cap = None
        self.thread = None
        self.running = False
        self.video_mode = False
        self.frame = None
        self.raw_frame = None
        self.heat = None
        self.error = ""
        self.source = "Arrêté"
        self.last_kind = "video"
        self.last_value = "data/restaurant.mp4"
        self.fps = 0.0
        self.unique_ids = set()
        self.timeline = deque(maxlen=60)
        self.last_timeline_ts = 0.0
        self.stats = {
            "people": 0,
            "staff": 0,
            "unique_people": 0,
            "occupied_tables": 0,
            "free_tables": 0,
            "dirty_tables": 0,
            "total_tables": 0,
            "occupancy_rate": 0.0,
            "fps": 0.0,
            "model_mode": self.cfg.get("model_mode", "persons_zones"),
            "device": _resolve_device(self.cfg.get("device", "auto")),
            "tables": [],
            "timeline": [],
        }
        self.sessions = {}
        self.started = {}
        self.session_started_ts = {}
        self.last_seen = {}
        self.pending_since = {}
        self.states = {}
        self.registry = TableRegistry()
        self.staff_filter = StaffFilter()
        self.staff_model = None
        self.person_model = None
        self.finder = TableFinder()
        self.auto_people = None
        self.rooms = Rooms()
        self.guests = GuestCounter()
        self.still = Stillness()
        self.hidden = HiddenGuests()
        self.replay = False
        self.plan = None  # tables de chaque image, connues d'avance pour une vidéo courte
        self.position = 0
        self.frame_number = 0
        self.outlines = {}
        self.search_wanted = False
        self.search_step = None
        self.last_analysis = 0.0

    def _load_config(self):
        cfg = json.loads(json.dumps(DEFAULT_CONFIG))
        if CONFIG_PATH.exists():
            loaded = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
            cfg.update(loaded)
            if "auto_ready" not in loaded:
                # Fichier d'une version précédente : le mode automatique devient le mode normal.
                cfg["model_mode"] = "auto"
            if "state_classes" in loaded and isinstance(loaded["state_classes"], dict):
                merged = json.loads(json.dumps(DEFAULT_CONFIG["state_classes"]))
                merged.update(loaded["state_classes"])
                cfg["state_classes"] = merged
        return cfg

    def _save_config(self):
        tmp = CONFIG_PATH.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps(self.cfg, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        tmp.replace(CONFIG_PATH)

    def get_config(self):
        with self.lock:
            cfg = json.loads(json.dumps(self.cfg))
            if cfg["model_mode"] == "auto":
                cfg["tables"] = [
                    {"id": t.id, "name": t.name, "polygon": polygon, "seats": t.seats}
                    for t, polygon in self._placed_tables()
                ]
            return cfg

    def _placed_tables(self):
        """Tables visibles sur l'image courante, avec leur contour."""
        if self.plan is not None:
            return self.plan.tables[self.plan.index(self.position)]
        return self.rooms.visible()

    def find_tables_again(self):
        """Relance la recherche automatique des tables sur la source en cours."""
        if not self.running:
            raise RuntimeError("Lance d'abord une vidéo, une photo ou une caméra.")
        self.search_wanted = True

    def update_tables(self, tables):
        cleaned = []
        for idx, t in enumerate(tables, start=1):
            poly = t.get("polygon", [])
            if len(poly) < 3:
                raise ValueError(f"La table {t.get('name') or idx} doit avoir au moins 3 points.")
            norm_poly = []
            for pt in poly:
                x = max(0.0, min(1.0, float(pt[0])))
                y = max(0.0, min(1.0, float(pt[1])))
                norm_poly.append([round(x, 4), round(y, 4)])
            tid = str(t.get("id") or f"T{idx}").strip() or f"T{idx}"
            name = str(t.get("name") or f"Table {idx}").strip() or f"Table {idx}"
            seats = max(1, min(30, int(t.get("seats") or 4)))
            cleaned.append({"id": tid, "name": name, "polygon": norm_poly, "seats": seats})
        with self.lock:
            valid_ids = {t["id"] for t in cleaned}
            for tid in list(self.sessions.keys()):
                if tid not in valid_ids:
                    self._finish(tid)
                    self.session_started_ts.pop(tid, None)
                    self.states.pop(tid, None)
                    self.last_seen.pop(tid, None)
                    self.pending_since.pop(tid, None)
            if self.cfg["model_mode"] == "auto":
                # Correction valable pour la salle affichée, jamais pour la vidéo suivante.
                if self.plan is not None:
                    self.plan.correct(self.position, Rooms.edited(cleaned))
                elif self.rooms.current is not None:
                    self.rooms.correct(cleaned)
            else:
                self.cfg["tables"] = cleaned
                self._save_config()
            return json.loads(json.dumps(cleaned))

    def update_settings(self, updates):
        with self.lock:
            if "model" in updates and str(updates["model"]).strip():
                self.cfg["model"] = str(updates["model"]).strip()
            if "model_mode" in updates:
                mode = str(updates["model_mode"]).strip()
                if mode not in ("auto", "persons_zones", "table_states"):
                    raise ValueError("Mode de modèle invalide.")
                self.cfg["model_mode"] = mode
            if "device" in updates:
                self.cfg["device"] = str(updates["device"]).strip() or "auto"
            if "confidence" in updates:
                self.cfg["confidence"] = round(max(0.05, min(0.95, float(updates["confidence"]))), 2)
            if "imgsz" in updates:
                val = int(updates["imgsz"])
                val = max(256, min(1280, (val // 32) * 32))
                self.cfg["imgsz"] = val
            if "loop_video" in updates:
                self.cfg["loop_video"] = bool(updates["loop_video"])
            if "anchor" in updates:
                anchor = str(updates["anchor"]).strip()
                if anchor not in ("bottom", "center"):
                    raise ValueError("Point d'ancrage invalide.")
                self.cfg["anchor"] = anchor
            if "min_presence_seconds" in updates:
                self.cfg["min_presence_seconds"] = round(max(0.0, min(60.0, float(updates["min_presence_seconds"]))), 1)
            if "exit_grace_seconds" in updates:
                self.cfg["exit_grace_seconds"] = round(max(0.0, min(60.0, float(updates["exit_grace_seconds"]))), 1)
            if "lost_table_seconds" in updates:
                self.cfg["lost_table_seconds"] = round(max(0.0, min(600.0, float(updates["lost_table_seconds"]))), 1)
            if "ignore_staff" in updates:
                self.cfg["ignore_staff"] = bool(updates["ignore_staff"])
            if "staff_threshold" in updates:
                self.cfg["staff_threshold"] = round(max(0.1, min(0.95, float(updates["staff_threshold"]))), 2)
            if "heatmap_alpha" in updates:
                self.cfg["heatmap_alpha"] = round(max(0.1, min(1.0, float(updates["heatmap_alpha"]))), 2)
            if "heatmap_blur" in updates:
                self.cfg["heatmap_blur"] = _safe_blur_kernel(updates["heatmap_blur"])
            self._save_config()
            return self.get_config()

    def _finish(self, tid):
        sid, stamp = self.sessions.pop(tid), self.started.pop(tid, "")
        if sid is not None:
            database.finish(sid, stamp)

    def _start_replay(self):
        """La vidéo recommence : les durées affichées continuent, sans enregistrer deux fois les visites."""
        with self.lock:
            self.replay = True
            for tid in list(self.sessions):
                self._finish(tid)
                self.sessions[tid] = None

    def _close_all_sessions(self):
        with self.lock:
            for tid in list(self.sessions.keys()):
                self._finish(tid)
            self.session_started_ts.clear()
            self.last_seen.clear()
            self.pending_since.clear()
            self.states.clear()

    def _reset_tracker(self):
        for model in (self.model, self.person_model, self.auto_people):
            try:
                predictor = getattr(model, "predictor", None)
                if predictor is not None and hasattr(predictor, "trackers"):
                    for tr in predictor.trackers:
                        if hasattr(tr, "reset"):
                            tr.reset()
            except Exception:
                pass
        # Les numéros de suivi repartent de zéro : l'ancien classement ne vaut plus.
        self.staff_filter = StaffFilter()

    def _ensure_model(self, model_name):
        if self.model is not None and self.loaded_model_name == model_name:
            return self.model
        candidate = Path(model_name)
        if not candidate.is_absolute():
            local = ROOT / candidate
            if local.exists():
                candidate = local
        self.model = YOLO(str(candidate))
        self.loaded_model_name = model_name
        return self.model

    def _load_side_model(self, name):
        path = ROOT / name
        return YOLO(str(path if path.exists() else name))

    def _track_people(self, model, frame, conf, imgsz, device):
        """Renvoie [(boîte en pixels, numéro de suivi ou None)]."""
        result = model.track(
            frame, persist=True, classes=[0], conf=conf, imgsz=imgsz, device=device, verbose=False
        )[0]
        if result.boxes is None or result.boxes.xyxy is None:
            return []
        boxes = result.boxes.xyxy.cpu().tolist()
        ids = result.boxes.id.int().cpu().tolist() if result.boxes.id is not None else [None] * len(boxes)
        return list(zip(boxes, ids))

    def _score_staff(self, frame, people, cfg, device, now):
        """Juge l'apparence des personnes suivies, quelques fois par seconde au plus."""
        staff_path = ROOT / cfg.get("staff_model", DEFAULT_CONFIG["staff_model"])
        if not staff_path.is_file():
            return
        todo = [(box, tid) for box, tid in people if tid is not None and self.staff_filter.needs_score(tid, now)]
        if not todo:
            return
        if self.staff_model is None:
            self.staff_model = YOLO(str(staff_path))
        crops = [person_crop(frame, box) for box, _ in todo]
        results = self.staff_model.predict(crops, imgsz=224, device=device, verbose=False)
        threshold = float(cfg.get("staff_threshold", DEFAULT_CONFIG["staff_threshold"]))
        if cfg.get("model_mode") == "auto":
            # Ceux qui circulent sont déjà écartés : ici il faut une tenue vraiment nette.
            threshold = max(threshold, AUTO_STAFF_LOOK)
        for (_, tid), result in zip(todo, results):
            index = next(i for i, name in result.names.items() if name == STAFF_LABEL)
            self.staff_filter.add_score(tid, float(result.probs.data[index]), threshold, now)

    def start(self, kind, value=""):
        self.stop()
        with self.lock:
            self.error = ""
            self.frame = None
            self.raw_frame = None
            self.heat = None
            self.fps = 0.0
            self.unique_ids.clear()
            self.timeline.clear()
            self.last_timeline_ts = 0.0
            self.last_kind = kind
            self.last_value = value
            self.registry = TableRegistry()
            self.staff_filter = StaffFilter()
            self.rooms = Rooms()
            self.guests = GuestCounter()
            self.still = Stillness()
            self.hidden = HiddenGuests()
            self.replay = False
            self.plan = None
            self.outlines = {}
            self.search_wanted = True
            self.stats = {**self.stats, "tables": [], "total_tables": 0, "occupied_tables": 0, "free_tables": 0}
        self._reset_tracker()

        if kind == "video":
            p = Path(value.strip() or "data/restaurant.mp4")
            if not p.is_absolute():
                p = ROOT / p
            p = p.resolve()
            if not p.is_file():
                self.error = f"Fichier vidéo introuvable : {p}"
                raise RuntimeError(self.error)
            still = p.suffix.lower() in IMAGE_EXTS
            cap = StillImage(p) if still else cv2.VideoCapture(str(p))
            self.source = f"{'Photo' if still else 'Vidéo'} : {p.name}"
            self.video_mode = not still
        elif kind == "webcam":
            cap = cv2.VideoCapture(int(value or 0))
            self.source = f"Webcam ({value or 0})"
            self.video_mode = False
        elif kind == "phone":
            if not value.strip():
                raise ValueError("Saisis l'URL du flux vidéo du téléphone.")
            cap = cv2.VideoCapture(value.strip())
            self.source = "Téléphone IP"
            self.video_mode = False
        else:
            raise ValueError("Source inconnue.")

        if not cap.isOpened():
            cap.release()
            self.error = "Impossible d'ouvrir la source. Vérifie le chemin, la caméra ou l'URL."
            raise RuntimeError(self.error)

        self.cap = cap
        self._close_all_sessions()
        self.running = True
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=60)  # la recherche des tables finit son image en cours
        if self.cap:
            self.cap.release()
            self.cap = None
        self._close_all_sessions()
        self.fps = 0.0

    def _classify_table_state(self, label, state_classes):
        norm = str(label or "").strip().lower()
        for state, names in state_classes.items():
            if norm in [str(n).strip().lower() for n in names]:
                return state
        if "dirty" in norm or "sale" in norm or "clean" in norm:
            return "dirty"
        if "occ" in norm or "busy" in norm:
            return "occupied"
        if "free" in norm or "libre" in norm or "empty" in norm:
            return "free"
        return "free"

    def _draw_label(self, img, text, origin, color, scale=0.52):
        h, w = img.shape[:2]
        x, y = int(origin[0]), int(origin[1])
        (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
        x = max(4, min(w - tw - 8, x))
        y = max(th + 8, min(h - baseline - 4, y))
        cv2.rectangle(img, (x - 3, y - th - 5), (x + tw + 5, y + baseline + 3), (12, 18, 30), -1)
        cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)

    def _update_session_state(self, tid, present, now, min_presence, exit_grace):
        old = self.states.get(tid, False)
        pending = False
        if present:
            self.last_seen[tid] = now
            if not old:
                start_pending = self.pending_since.setdefault(tid, now)
                if now - start_pending >= min_presence:
                    sid, stamp = (None, "") if self.replay else database.start(tid)
                    self.sessions[tid] = sid
                    self.started[tid] = stamp
                    self.session_started_ts[tid] = now
                    self.pending_since.pop(tid, None)
                    self.states[tid] = True
                    return True, False, 0
                pending = True
                return False, True, int(now - start_pending)
            return True, False, int(now - self.session_started_ts.get(tid, now))

        self.pending_since.pop(tid, None)
        if old:
            if now - self.last_seen.get(tid, 0) < exit_grace:
                return True, False, int(now - self.session_started_ts.get(tid, now))
            if tid in self.sessions:
                self._finish(tid)
            self.session_started_ts.pop(tid, None)
        self.states[tid] = False
        return False, pending, 0

    def loop(self):
        worker = ThreadPoolExecutor(1)
        explorer = ThreadPoolExecutor(1)  # regarde les tables pendant que l'autre suit les gens
        watching = looking = None
        looked_at = 0.0
        watched = ([], 0, 0)
        try:
            prev_ts = time.perf_counter()
            clock_start, frames_read = prev_ts, 0
            source_fps = self.cap.get(cv2.CAP_PROP_FPS) if self.video_mode else 0.0
            if not 1.0 <= source_fps <= 240.0:
                source_fps = 0.0
            restarted = False
            position = 0  # numéro de l'image dans le fichier
            while self.running:
                if source_fps:
                    # Fichier vidéo lu en temps réel, sinon les durées d'occupation sont fausses :
                    # on attend si l'analyse est en avance, on saute des images si elle est en retard.
                    due = (time.perf_counter() - clock_start) * source_fps
                    if frames_read > due:
                        time.sleep((frames_read - due) / source_fps)
                    while frames_read + 1 < due and self.cap.grab():
                        frames_read += 1
                        position += 1
                frames_read += 1
                position += 1
                ok, frame = self.cap.read()
                if not ok or frame is None:
                    if self.video_mode and self.get_config().get("loop_video", True):
                        if watching is not None:
                            watching.result()
                            watching = None
                        if self.get_config().get("model_mode") == "auto":
                            self._start_replay()
                        else:
                            self._close_all_sessions()
                        self._reset_tracker()
                        self.registry.clear_votes()
                        restarted = True
                        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        position = 1
                        clock_start, frames_read = time.perf_counter(), 1
                        ok, frame = self.cap.read()
                    if not ok or frame is None:
                        self.error = "Aucune image disponible : la vidéo est vide, illisible ou arrivée à sa fin."
                        self.running = False
                        break

                cfg = self.get_config()
                model_name = cfg.get("model", "yolo11n.pt")
                model_mode = cfg.get("model_mode", "persons_zones")
                device = _resolve_device(cfg.get("device", "auto"))
                conf = float(cfg.get("confidence", 0.35))
                imgsz = int(cfg.get("imgsz", 640))
                anchor = cfg.get("anchor", "bottom")
                min_presence = float(cfg.get("min_presence_seconds", 2.5))
                exit_grace = float(cfg.get("exit_grace_seconds", 2.5))

                if model_mode == "auto":
                    if self.search_wanted:
                        if watching is not None:
                            watching.result()
                            watching = None
                        if looking is not None:
                            looking[0].result()
                            looking = None
                        watched = ([], 0, 0)
                        self._search_tables(frame, device)
                        self.position = position - 1
                        restarted = False
                        clock_start, frames_read = time.perf_counter(), 1
                        continue
                    first_load = self.auto_people is None
                    model = self._load_auto_people()
                else:
                    first_load = self.model is None or self.loaded_model_name != model_name
                    model = self._ensure_model(model_name)
                if first_load:
                    clock_start, frames_read = time.perf_counter(), 1

                h, w = frame.shape[:2]
                if self.heat is None or self.heat.shape != (h, w):
                    self.heat = np.zeros((h, w), np.float32)

                heat_radius = max(8, min(w, h) // 48)
                now = time.time()
                out = frame.copy()
                table_data = []
                people_count = 0
                staff_count = 0
                ignore_staff = bool(cfg.get("ignore_staff", True))
                self.staff_filter.forget_old(now)
                occupied = 0
                dirty = 0

                if model_mode == "auto":
                    # L'analyse tourne à côté : l'image reste fluide même sur un ordinateur lent.
                    if watching is not None and watching.done():
                        watched, watching = watching.result(), None
                        self._count_analysis()
                    if self._follow_camera(frame, restarted, position - 1):
                        if watching is not None:
                            watching.result()
                            watching = None
                        watched = ([], 0, 0)
                        self._leave_room()
                        looked_at = 0.0
                    restarted = False
                    if looking is not None and looking[0].done():
                        found, visit = looking[0].result(), looking[1]
                        looking = None
                        with self.lock:
                            self.rooms.learn(visit, found)
                    if looking is None and now - looked_at >= AUTO_LOOK_EVERY and self.plan is None and self.rooms.wants_look():
                        looked_at = now
                        looking = (explorer.submit(self.finder.find, [frame.copy()], device), self.rooms.begin_look())
                    with self.lock:
                        placed = self._placed_tables()
                    if watching is None:
                        watching = worker.submit(
                            self._watch_tables, model, frame, cfg, device, now, placed, self._camera_place()
                        )
                    table_data, people_count, staff_count = watched
                    table_data = self._put_in_place(table_data, placed)
                    occupied = sum(t["occupied"] for t in table_data)
                elif model_mode == "table_states":
                    result = model.predict(
                        frame,
                        conf=conf,
                        imgsz=imgsz,
                        device=device,
                        agnostic_nms=True,
                        verbose=False,
                    )[0]
                    lost_after = float(cfg.get("lost_table_seconds", 20.0))
                    if self.registry.set_zones(cfg.get("tables", [])):
                        self._close_all_sessions()
                    state_classes = cfg.get("state_classes", DEFAULT_CONFIG["state_classes"])
                    names = result.names or {}
                    detections = []
                    people = []
                    if ignore_staff:
                        if self.person_model is None:
                            self.person_model = self._load_side_model(cfg.get("person_model", "yolo11n.pt"))
                        tracked = self._track_people(self.person_model, frame, conf, imgsz, device)
                        self._score_staff(frame, tracked, cfg, device, now)
                        for (px1, py1, px2, py2), pid in tracked:
                            is_staff = self.staff_filter.is_staff(pid)
                            not_client = is_staff or self.staff_filter.is_pending(pid)
                            people.append(((px1 / w, py1 / h, px2 / w, py2 / h), not_client))
                            if is_staff:
                                staff_count += 1
                                cv2.rectangle(out, (int(px1), int(py1)), (int(px2), int(py2)), (200, 170, 120), 2)
                                self._draw_label(out, "Serveur", (px1, py1 - 6), (200, 170, 120), 0.48)
                    if result.boxes is not None:
                        for b, cls_id, score in zip(
                            result.boxes.xyxyn.cpu().tolist(),
                            result.boxes.cls.int().cpu().tolist(),
                            result.boxes.conf.cpu().tolist(),
                        ):
                            state = self._classify_table_state(names.get(cls_id, str(cls_id)), state_classes)
                            if state == "occupied" and only_staff_at(b, people):
                                # Un serveur seul à la table : elle garde l'état qu'elle avait avant lui.
                                state = self.registry.state_with_staff(b, now)
                            detections.append((tuple(b), state, score))
                    seen = self.registry.update(detections, now)
                    slots = self.registry.confirmed(now, lost_after)

                    for slot in slots:
                        tid = slot.id
                        visible = tid in seen
                        # Table masquée : on garde son dernier état au lieu de clore la visite.
                        is_busy, pending, dur = self._update_session_state(
                            tid, slot.state == "occupied", now, min_presence, exit_grace
                        )
                        if is_busy:
                            state, color, status_text = "occupied", (40, 60, 240), f"OCCUPEE ({dur}s)"
                            occupied += 1
                        elif pending:
                            state, color, status_text = "pending", (0, 190, 255), f"CONFIRM. {dur}s"
                        elif slot.state == "dirty":
                            state, color, status_text = "dirty", (0, 175, 255), "A NETTOYER"
                            dirty += 1
                        else:
                            state, color, status_text = "free", (50, 210, 90), "LIBRE"

                        x1, y1, x2, y2 = (int(v * s) for v, s in zip(slot.box, (w, h, w, h)))
                        if visible and slot.state == "occupied":
                            cv2.circle(self.heat, ((x1 + x2) // 2, (y1 + y2) // 2), heat_radius, 1.0, -1)
                        suffix = f"{int(seen[tid] * 100)}%" if visible else "(masquee)"
                        cv2.rectangle(out, (x1, y1), (x2, y2), color, 3 if visible else 1)
                        self._draw_label(out, f"{slot.name} - {status_text} {suffix}", (x1, y1 - 6), color)
                        table_data.append(
                            {
                                "id": tid,
                                "name": slot.name,
                                "state": state,
                                "occupied": bool(is_busy),
                                "pending": bool(pending),
                                "people": None,
                                "box": [round(float(v), 4) for v in slot.box],
                                "duration_seconds": int(dur),
                            }
                        )

                    # Tables perdues depuis trop longtemps : leur visite se termine.
                    active_ids = {slot.id for slot in slots}
                    for tid in list(self.sessions.keys()):
                        if tid not in active_ids:
                            self._update_session_state(tid, False, now, min_presence, exit_grace)
                    people_count = None
                else:
                    tracked = self._track_people(model, frame, conf, imgsz, device)
                    if ignore_staff:
                        self._score_staff(frame, tracked, cfg, device, now)
                    zones = [
                        (t["id"], np.array([[int(x * w), int(y * h)] for x, y in t["polygon"]], np.int32))
                        for t in cfg.get("tables", [])
                        if len(t.get("polygon", [])) >= 3
                    ]
                    positions = []
                    for b, tid in tracked:
                        x1, y1, x2, y2 = map(int, b)
                        cx = (x1 + x2) // 2
                        cy = (y1 + y2) // 2
                        ax, ay = (cx, y2 - 4) if anchor == "bottom" else (cx, cy)
                        is_staff = False
                        if ignore_staff and tid is not None:
                            table = next(
                                (z for z, poly in zones if cv2.pointPolygonTest(poly, (float(ax), float(ay)), False) >= 0),
                                None,
                            )
                            self.staff_filter.at_table(tid, table, now)
                            is_staff = self.staff_filter.is_staff(tid)
                        color = (200, 170, 120) if is_staff else (55, 214, 163)
                        if is_staff:
                            staff_count += 1
                            self.unique_ids.discard(int(tid))
                        else:
                            positions.append((ax, ay))
                            if tid is not None:
                                self.unique_ids.add(int(tid))
                        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
                        cv2.circle(out, (max(0, min(w - 1, ax)), max(0, min(h - 1, ay))), 4, (0, 230, 255), -1)
                        lbl = "Serveur" if is_staff else (f"Client {tid}" if tid is not None else "Personne")
                        self._draw_label(out, lbl, (x1, y1 - 6), color, 0.48)
                        if not is_staff and 0 <= ax < w and 0 <= ay < h:
                            cv2.circle(self.heat, (ax, ay), heat_radius, 1.0, -1)

                    people_count = len(positions)
                    for t in cfg.get("tables", []):
                        raw_poly = t.get("polygon", [])
                        if len(raw_poly) < 3:
                            continue
                        poly = np.array([[int(x * w), int(y * h)] for x, y in raw_poly], np.int32)
                        count = sum(
                            cv2.pointPolygonTest(poly, (float(px), float(py)), False) >= 0
                            for px, py in positions
                        )
                        tid = t["id"]
                        is_busy, pending, dur = self._update_session_state(
                            tid, count > 0, now, min_presence, exit_grace
                        )
                        if is_busy:
                            occupied += 1
                            color = (45, 70, 245)
                            state = "occupied"
                            status_txt = f"OCCUPEE ({dur}s)"
                        elif pending:
                            color = (0, 190, 255)
                            state = "pending"
                            status_txt = f"CONFIRM. {dur}s"
                        else:
                            color = (55, 214, 100)
                            state = "free"
                            status_txt = "LIBRE"

                        overlay = out.copy()
                        cv2.fillPoly(overlay, [poly], color)
                        cv2.addWeighted(overlay, 0.14, out, 0.86, 0, out)
                        cv2.polylines(out, [poly], True, color, 3)
                        self._draw_label(
                            out,
                            f"{t['name']} - {status_txt} ({count})",
                            (poly[0][0], poly[0][1] - 6),
                            color,
                            0.5,
                        )
                        table_data.append(
                            {
                                "id": tid,
                                "name": t["name"],
                                "state": state,
                                "occupied": bool(is_busy),
                                "pending": bool(pending),
                                "people": int(count),
                                "box": [
                                    min(x for x, _ in raw_poly),
                                    min(y for _, y in raw_poly),
                                    max(x for x, _ in raw_poly),
                                    max(y for _, y in raw_poly),
                                ],
                                "duration_seconds": int(dur),
                            }
                        )

                now_perf = time.perf_counter()
                dt = max(1e-4, now_perf - prev_ts)
                prev_ts = now_perf
                inst_fps = 1.0 / dt
                if model_mode != "auto":
                    self.fps = inst_fps if self.fps == 0 else (self.fps * 0.8 + inst_fps * 0.2)

                total = len(table_data)
                free_tables = max(0, total - occupied - dirty)
                rate = round(100.0 * occupied / total, 1) if total else 0.0

                seats = sum(t.get("seats") or 0 for t in table_data)
                seated = sum(t["people"] or 0 for t in table_data) if model_mode == "auto" else None

                people_txt = "" if people_count is None else f"Clients: {people_count}  |  "
                if model_mode != "auto":
                    # En mode automatique, la page dessine elle-même les tables par-dessus l'image.
                    self._draw_label(
                        out,
                        f"{people_txt}Occupees: {occupied}/{total}  |  {self.fps:.1f} FPS",
                        (12, 28),
                        (0, 235, 255),
                        0.62,
                    )

                if now - self.last_timeline_ts >= 2.0:
                    self.timeline.append(
                        {
                            "t": time.strftime("%H:%M:%S"),
                            "rate": rate,
                            "people": people_count,
                            "occupied": occupied,
                        }
                    )
                    self.last_timeline_ts = now

                with self.lock:
                    self.raw_frame = frame.copy()
                    self.frame = out
                    self.frame_number += 1
                    self.outlines = {t["id"]: t["polygon"] for t in table_data if "polygon" in t}
                    self.stats = {
                        "exploring": model_mode == "auto" and self.plan is None and self.rooms.current.looks == 0,
                        "people": people_count,
                        "seated": seated,
                        "seats": int(seats),
                        "staff": staff_count if ignore_staff else None,
                        "unique_people": len(self.unique_ids),
                        "occupied_tables": int(occupied),
                        "free_tables": int(free_tables),
                        "dirty_tables": int(dirty),
                        "total_tables": int(total),
                        "occupancy_rate": rate,
                        "fps": round(self.fps, 1),
                        "model_mode": model_mode,
                        "device": device,
                        "tables": table_data,
                        "timeline": list(self.timeline),
                    }
                time.sleep(0.005)
        except Exception as e:
            self.error = f"Erreur pendant le traitement vidéo : {e}"
            self.running = False
        finally:
            worker.shutdown(wait=True)
            explorer.shutdown(wait=True)
            self._close_all_sessions()

    def _count_analysis(self):
        """Nombre d'analyses par seconde, distinct du nombre d'images affichées."""
        now = time.perf_counter()
        rate = 1.0 / max(1e-3, now - self.last_analysis)
        self.last_analysis = now
        self.fps = rate if self.fps == 0 else self.fps * 0.8 + min(rate, 60) * 0.2

    def _load_auto_people(self):
        if self.auto_people is None:
            for name in AUTO_PEOPLE_MODELS:
                try:
                    self.auto_people = self._load_side_model(name)
                    break
                except Exception:
                    if name == AUTO_PEOPLE_MODELS[-1]:
                        raise
        return self.auto_people

    def _sample_frames(self, first):
        """Images réparties dans la vidéo : un client qui cache une table finit par bouger."""
        if isinstance(self.cap, StillImage):
            return [first]
        if self.video_mode:
            path = Path(self.last_value.strip() or "data/restaurant.mp4")
            other = cv2.VideoCapture(str(path if path.is_absolute() else ROOT / path))
            count = int(other.get(cv2.CAP_PROP_FRAME_COUNT))
            frames = []
            for i in range(AUTO_LOOKS):
                other.set(cv2.CAP_PROP_POS_FRAMES, int(count * (i + 0.5) / AUTO_LOOKS))
                ok, frame = other.read()
                if ok and frame is not None and frame.shape == first.shape:
                    frames.append(frame)
            other.release()
            return frames or [first]
        frames, last = [first], time.time()
        while self.running and len(frames) < AUTO_LOOKS:
            ok, frame = self.cap.read()
            if not ok:
                break
            if time.time() - last >= 1.0:
                frames.append(frame)
                last = time.time()
        return frames

    @staticmethod
    def _same_view(first, frames):
        """Ne garde que les images prises du même point de vue : ailleurs, les tables ont bougé."""
        start = small_gray(first)
        kept = []
        for frame in frames:
            gray = small_gray(frame)
            matrix = register(start, gray)
            if matrix is not None:
                if shift(matrix, start.shape) < 0.012:
                    kept.append(frame)
            elif looks_alike(start, gray) > 0.95:
                kept.append(frame)
        # Caméra mobile ou vidéo montée : on part de l'image affichée, la suite complétera.
        return kept if len(kept) >= 3 else [first]

    def _camera_place(self):
        if self.plan is not None:
            return self.plan.steps[self.plan.index(self.position)].matrix
        return self.rooms.camera.matrix

    def _follow_camera(self, frame, restarted, position):
        """Déplace les tables avec la caméra. Renvoie True si un nouveau plan commence."""
        with self.lock:
            before, self.position = self.position, position
            if self.plan is not None:
                old, new = (self.plan.shot(self.plan.index(p)) for p in (before, position))
                return old != new or restarted and self.plan.shots[new].moved
            if not restarted:
                return self.rooms.follow(frame)
            return self.rooms.restart(frame)

    def _leave_room(self):
        """Nouveau plan : les gens et les tables de l'ancien ne sont plus à l'écran."""
        self._close_all_sessions()
        self._reset_tracker()
        self.guests = GuestCounter()
        self.still = Stillness()
        self.hidden = HiddenGuests()
        self.heat[:] = 0

    @staticmethod
    def _put_in_place(rows, placed):
        """Remet les résultats de la dernière analyse sur l'image courante."""
        where = {table.id: polygon for table, polygon in placed}
        out = []
        for row in rows:
            polygon = where.get(row["id"])
            if polygon is not None:
                xs, ys = zip(*polygon)
                out.append({**row, "polygon": polygon, "box": [min(xs), min(ys), max(xs), max(ys)]})
        return out

    def _read_ahead(self, device) -> bool:
        """Vidéo courte : trouve les tables de toutes ses images avant de la montrer."""
        path = Path(self.last_value.strip() or "data/restaurant.mp4")

        def progress(part):
            self.search_step = [int(100 * part), 100]
            return self.running

        progress(0)
        plan = make_plan(path if path.is_absolute() else ROOT / path, self.finder, device, progress)
        if plan is None:
            return False
        self._close_all_sessions()
        with self.lock:
            self.guests = GuestCounter()
            self.still = Stillness()
            self.hidden = HiddenGuests()
            self.plan = plan
        return True

    def _search_tables(self, frame, device):
        """Cherche les tables de la salle affichée, en repartant de zéro."""
        self.search_wanted = False
        with self.lock:
            self.search_step = [0, AUTO_LOOKS]
            self.plan = None
            self.raw_frame = self.frame = frame.copy()
            self.outlines = {}
            self.frame_number += 1
        try:
            if self.video_mode and self._read_ahead(device):
                return
            frames = self._same_view(frame, self._sample_frames(frame))

            def progress(done):
                self.search_step = [done, len(frames)]
                return self.running

            progress(0)
            found = self.finder.find(frames, device, progress)
            self._close_all_sessions()
            with self.lock:
                self.guests = GuestCounter()
                self.still = Stillness()
                self.hidden = HiddenGuests()
                self.rooms = Rooms()
                self.rooms.follow(frame)
                self.rooms.fill(found, len(frames))
        finally:
            self.search_step = None

    def _watch_tables(self, model, frame, cfg, device, now, placed, place):
        """Associe chaque client à une table. Renvoie (tables, clients visibles, serveurs visibles)."""
        h, w = frame.shape[:2]
        ignore_staff = bool(cfg.get("ignore_staff", True))
        min_presence = float(cfg.get("min_presence_seconds", 2.5))
        exit_grace = max(AUTO_EXIT_GRACE, float(cfg.get("exit_grace_seconds", 2.5)))
        tables = [{"id": t.id, "name": t.name, "seats": t.seats, "polygon": polygon} for t, polygon in placed]
        polygons = [np.float32(t["polygon"]) * np.float32([w, h]) for t in tables]
        polygons = [cv2.convexHull(p).reshape(-1, 2) for p in polygons]

        tracked = drop_doubles(self._track_people(model, frame, AUTO_PEOPLE_CONF, AUTO_PEOPLE_SIZE, device))
        if ignore_staff:
            self._score_staff(frame, tracked, cfg, device, now)
        self.rooms.camera.people = [(x0 / w, y0 / h, x1 / w, y1 / h) for (x0, y0, x1, y1), _ in tracked]
        counts = [0] * len(tables)
        clients = staff = 0
        radius = max(8, min(w, h) // 48)
        back = np.linalg.inv(place)
        spots = [
            warp([[x0 / w, y0 / h], [x1 / w, y1 / h]], back, (h, w)).ravel().tolist()
            for (x0, y0, x1, y1), _ in tracked
        ]
        settled = self.still.update(spots, now, [tid for _, tid in tracked])
        seats = [table_of(box, polygons, w) if still else None for (box, _), still in zip(tracked, settled)]
        if len(tables) == 1:
            boxes = [box for box, _ in tracked]
            able = [ok and (b[3] - b[1]) <= STANDING_RATIO * (b[2] - b[0]) for ok, b in zip(settled, boxes)]
            seats = join_neighbours(boxes, seats, able)
        guests, passers = [], []
        for index, ((box, tid), seat) in enumerate(zip(tracked, seats)):
            passers.append((spots[index], tid))
            if ignore_staff and tid is not None:
                self.staff_filter.at_table(tid, tables[seat]["id"] if seat is not None else None, now)
                over = self._stands_over(index, tracked, seats)
                serving = over == "debout" and self.staff_filter.seemed_staff(tid)
                serving = serving or over == "derrière" and self.staff_filter.look(tid) >= 0.6
                # Le temps passé debout à servir ne fait pas de lui un client de cette table.
                self.staff_filter.sit(tid, tables[seat]["id"] if seat is not None and not serving else None, now)
                if serving:
                    staff += 1
                    continue
                if self.staff_filter.is_staff(tid) and not self.staff_filter.is_settled(tid):
                    staff += 1
                    self.unique_ids.discard(int(tid))
                    continue
            clients += 1
            if tid is not None:
                self.unique_ids.add(int(tid))
            if seat is not None:
                counts[seat] += 1
                passers.pop()
                guests.append((spots[index], tables[seat]["id"], tid))
            cv2.circle(self.heat, (int((box[0] + box[2]) / 2), int(min(h - 1, box[3] - 4))), radius, 1.0, -1)

        behind = self.hidden.update(guests, passers, now)
        counts = [count + behind.count(t["id"]) for t, count in zip(tables, counts)]
        on_screen = {t["id"] for t in tables}
        for gone in [i for i in self.sessions if i not in on_screen]:
            self._update_session_state(gone, False, now, min_presence, exit_grace)
        rows = []
        if self.still.just_started(now):
            min_presence = 0.0  # ils étaient assis avant le début de la vidéo
        for table, count in zip(tables, counts):
            guests = self.guests.update(table["id"], count, now)
            busy, pending, seconds = self._update_session_state(
                table["id"], guests > 0, now, min_presence, exit_grace
            )
            xs, ys = zip(*table["polygon"])
            rows.append(
                {
                    "id": table["id"],
                    "name": table["name"],
                    "state": "occupied" if busy else "free",
                    "occupied": bool(busy),
                    "pending": bool(pending),
                    "people": max(1, guests) if busy else 0,
                    "seats": max(table["seats"], guests if busy else 0),
                    "polygon": table["polygon"],
                    "box": [min(xs), min(ys), max(xs), max(ys)],
                    "duration_seconds": int(seconds),
                }
            )
        return rows, clients, staff

    @staticmethod
    def _stands_over(index, tracked, seats) -> str:
        """« debout » si la personne dépasse nettement quelqu'un d'assis à la même table, « derrière » si le doute est permis."""
        if seats[index] is None:
            return ""
        x0, y0, x1, y1 = tracked[index][0]
        found = ""
        for i, (b, _) in enumerate(tracked):
            if i == index or seats[i] != seats[index]:
                continue
            tall, above = (y1 - y0) / (b[3] - b[1]), (b[1] - y0) / (b[3] - b[1])
            if tall > 1.4 and above > 0.3:
                return "debout"
            # Derrière la table, ses jambes sont cachées. Mais vu de haut, un client du fond a aussi la tête plus haut.
            if tall > 0.85 and above > 0.55:
                found = "derrière"
        return found

    def _render_heatmap(self):
        if self.heat is None or self.raw_frame is None:
            return None
        cfg = self.cfg
        alpha = float(cfg.get("heatmap_alpha", 0.65))
        blur_k = _safe_blur_kernel(cfg.get("heatmap_blur", 51))
        max_val = float(self.heat.max())
        if max_val <= 0:
            return self.raw_frame.copy()
        norm = np.clip((self.heat / max_val) * 255.0, 0, 255).astype(np.uint8)
        blurred = cv2.GaussianBlur(norm, (blur_k, blur_k), 0)
        bmax = float(blurred.max())
        if bmax > 0:
            blurred = np.clip((blurred / bmax) * 255.0, 0, 255).astype(np.uint8)
        colored = cv2.applyColorMap(blurred, cv2.COLORMAP_JET)
        weight = (blurred.astype(np.float32) / 255.0) * alpha
        weight = np.where(blurred > 12, weight, 0.0)[..., None]
        blended = self.raw_frame.astype(np.float32) * (1.0 - weight) + colored.astype(np.float32) * weight
        return np.clip(blended, 0, 255).astype(np.uint8)

    def jpeg(self, heat=False):
        with self.lock:
            if not self.running:
                return None
            img = self._render_heatmap() if heat else self.frame
        return self._encode(img)

    def live_frame(self, last):
        """(numéro, JPEG, contours des tables sur cette image), ou une image vide si rien de nouveau."""
        with self.lock:
            number, img, outlines = self.frame_number, self.frame, self.outlines
        if number == last or img is None:
            return last, None, {}
        return number, self._encode(img), outlines

    def _encode(self, img):
        if img is None:
            return None
        if img.shape[1] > 1600:
            img = cv2.resize(img, None, fx=1600 / img.shape[1], fy=1600 / img.shape[1], interpolation=cv2.INTER_AREA)
        ok, b = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        if not ok:
            self.error = "Impossible d'encoder l'image en JPEG."
            return None
        return b.tobytes()

    def editor_frame_jpeg(self, video_path=""):
        with self.lock:
            if self.raw_frame is not None:
                ok, b = cv2.imencode(".jpg", self.raw_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                if ok:
                    return b.tobytes()
        candidate = video_path.strip() or self.last_value or "data/restaurant.mp4"
        p = Path(candidate)
        if not p.is_absolute():
            p = ROOT / p
        p = p.resolve()
        if not p.is_file():
            return None
        cap = StillImage(p) if p.suffix.lower() in IMAGE_EXTS else cv2.VideoCapture(str(p))
        if not cap.isOpened():
            cap.release()
            return None
        ok, frame = cap.read()
        cap.release()
        if not ok or frame is None:
            return None
        ok, b = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        return b.tobytes() if ok else None

    def snapshot(self):
        with self.lock:
            return {
                **self.stats,
                "running": self.running,
                "error": self.error,
                "source": self.source,
                "search": self.search_step,
                "frame_ready": self.frame is not None,
            }


vision = Vision()
