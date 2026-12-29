from contextlib import asynccontextmanager
import json
from pathlib import Path
import re
import struct
import time
from typing import List
from urllib.parse import unquote

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app import database
from app.vision import IMAGE_EXTS, ROOT, vision

DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
ALLOWED_VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"} | IMAGE_EXTS
MAX_UPLOAD_BYTES = 500 * 1024 * 1024


@asynccontextmanager
async def lifespan(app: FastAPI):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    database.init_db()
    yield
    vision.stop()


app = FastAPI(title="AI Restaurant", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(ROOT / "static")), name="static")


class Source(BaseModel):
    type: str
    value: str = ""


class TableZone(BaseModel):
    id: str = ""
    name: str = ""
    polygon: List[List[float]]
    seats: int | None = None


class TablesPayload(BaseModel):
    tables: List[TableZone]


class SettingsPayload(BaseModel):
    model: str | None = None
    model_mode: str | None = None
    device: str | None = None
    confidence: float | None = None
    imgsz: int | None = None
    loop_video: bool | None = None
    anchor: str | None = None
    min_presence_seconds: float | None = None
    exit_grace_seconds: float | None = None
    lost_table_seconds: float | None = None
    heatmap_alpha: float | None = None
    heatmap_blur: int | None = None
    ignore_staff: bool | None = None
    staff_threshold: float | None = None


def _sanitize_filename(name: str) -> str:
    base = Path(name or "video.mp4").name
    ext = Path(base).suffix.lower()
    if ext not in ALLOWED_VIDEO_EXTS:
        raise HTTPException(400, f"Format non supporté ({ext}). Utilise une vidéo mp4, avi, mov, mkv ou webm, ou une photo jpg ou png.")
    stem = re.sub(r"[^a-zA-Z0-9._-]+", "_", Path(base).stem).strip("._-") or "video"
    return f"{stem}{ext}"


@app.get("/", response_class=HTMLResponse)
def home():
    return (ROOT / "static" / "index.html").read_text(encoding="utf-8")


@app.post("/api/source")
def source(req: Source):
    try:
        vision.start(req.type, req.value)
        return {"ok": True, "message": "Analyse démarrée."}
    except Exception as e:
        vision.error = str(e)
        raise HTTPException(400, str(e))


@app.post("/api/stop")
def stop():
    vision.stop()
    return {"ok": True}


@app.get("/api/videos")
def list_videos():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    files = sorted(
        [
            f"data/{p.name}"
            for p in DATA_DIR.iterdir()
            if p.is_file() and p.suffix.lower() in ALLOWED_VIDEO_EXTS
        ]
    )
    return {"videos": files}


@app.get("/api/models")
def list_models():
    found = []
    for p in sorted(ROOT.glob("*.pt")):
        found.append(p.name)
    if MODELS_DIR.exists():
        for p in sorted(MODELS_DIR.glob("*.pt")):
            found.append(f"models/{p.name}")
    return {"models": found or ["yolo11n.pt"]}


@app.post("/api/upload")
async def upload_video(request: Request):
    raw_name = unquote(request.headers.get("X-Filename", "upload.mp4"))
    safe_name = _sanitize_filename(raw_name)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    dest = DATA_DIR / safe_name
    total = 0
    try:
        with dest.open("wb") as f:
            async for chunk in request.stream():
                total += len(chunk)
                if total > MAX_UPLOAD_BYTES:
                    dest.unlink(missing_ok=True)
                    raise HTTPException(413, "Fichier trop volumineux (max 500 Mo).")
                f.write(chunk)
    except HTTPException:
        raise
    except Exception as e:
        dest.unlink(missing_ok=True)
        raise HTTPException(500, f"Échec de l'upload : {e}")
    if total == 0:
        dest.unlink(missing_ok=True)
        raise HTTPException(400, "Fichier vide.")
    return {"ok": True, "path": f"data/{safe_name}", "size": total}


@app.get("/api/config")
def get_config():
    return vision.get_config()


@app.put("/api/config/tables")
def save_tables(payload: TablesPayload):
    try:
        saved = vision.update_tables([t.model_dump() for t in payload.tables])
        return {"ok": True, "tables": saved}
    except Exception as e:
        raise HTTPException(400, str(e))


@app.post("/api/tables/detect")
def detect_tables():
    try:
        vision.find_tables_again()
        return {"ok": True}
    except Exception as e:
        raise HTTPException(400, str(e))


@app.put("/api/config/settings")
def save_settings(payload: SettingsPayload):
    try:
        updates = {k: v for k, v in payload.model_dump().items() if v is not None}
        cfg = vision.update_settings(updates)
        return {"ok": True, "config": cfg}
    except Exception as e:
        raise HTTPException(400, str(e))


@app.get("/api/frame")
def editor_frame(video: str = Query(default="")):
    b = vision.editor_frame_jpeg(video)
    if b is None:
        raise HTTPException(404, "Aucune image disponible pour configurer les tables.")
    return Response(content=b, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.get("/api/stats")
def stats():
    return vision.snapshot()


@app.get("/api/history")
def history():
    return {
        "items": database.history(),
        "daily": database.daily(),
        "by_table": database.table_summary(),
    }


@app.get("/api/history/export")
def export_history():
    csv_data = database.export_csv()
    return Response(
        content=csv_data.encode("utf-8-sig"),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="ai_restaurant_sessions.csv"'},
    )


@app.delete("/api/history")
def clear_history():
    deleted = database.clear_history()
    return {"ok": True, "deleted": deleted}


def stream(heat=False):
    def gen():
        while True:
            b = vision.jpeg(heat)
            if b:
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + b + b"\r\n"
                time.sleep(0.12 if heat else 0.035)
            else:
                time.sleep(0.15)

    return StreamingResponse(
        gen(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store"},
    )


@app.get("/api/live")
def live():
    """Images avec la place exacte des tables sur chacune, pour qu'elles ne soient jamais décalées.

    Chaque envoi : taille du JSON, JSON, taille du JPEG, JPEG (tailles sur 4 octets, gros-boutistes).
    """

    def gen():
        last = -1
        while vision.running:
            number, image, outlines = vision.live_frame(last)
            if image is None:
                time.sleep(0.01)
                continue
            last = number
            info = json.dumps(outlines).encode()
            yield struct.pack(">I", len(info)) + info + struct.pack(">I", len(image)) + image

    return StreamingResponse(gen(), media_type="application/octet-stream", headers={"Cache-Control": "no-store"})


@app.get("/video_feed")
def video():
    return stream(False)


@app.get("/heatmap")
def heatmap():
    return stream(True)
