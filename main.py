import os
import io
import re
import json
import base64
import threading
from urllib.parse import quote
from typing import List, Optional, Dict, Any, Union
from fastapi import FastAPI, HTTPException, status, File, UploadFile, Form, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import uvicorn
import numpy as np

import db
from face_engine import FaceRecognitionEngine
from drive_indexer import (
    index_drive_folders,
    parse_folder_links,
    fetch_drive_image_bytes,
    drive_download_url,
    drive_preview_url,
)

# Storage & DB setup
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
UPLOADS_DIR = os.path.join(DATA_DIR, "uploads")
STATIC_DIR = os.path.join(BASE_DIR, "static")
os.makedirs(UPLOADS_DIR, exist_ok=True)
os.makedirs(STATIC_DIR, exist_ok=True)
DB_PATH = os.path.join(DATA_DIR, "quickpic_faces.db")

_active_index_jobs: Dict[str, Dict[str, Any]] = {}
_jobs_lock = threading.Lock()

def init_db():
    db.init_db(DB_PATH)

init_db()

# Initialize InsightFace Engine (buffalo_sc: 14MB lightweight ArcFace model, ideal for 512MB RAM)
MODEL_NAME = os.environ.get("MODEL_NAME", "buffalo_sc")
engine = FaceRecognitionEngine(model_name=MODEL_NAME, ctx_id=0, det_size=(640, 640))

app = FastAPI(
    title="QuickPic Deep Face Recognition Service",
    description="InsightFace ArcFace 512-dim embedding extraction, SCRFD group-photo face detection, and vectorized Cosine Similarity search.",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

@app.get("/")
def root():
    index_file = os.path.join(STATIC_DIR, "index.html")
    if os.path.exists(index_file):
        return FileResponse(index_file)
    return api_info()

@app.get("/api/info")
def api_info():
    return {
        "status": "online",
        "service": "QuickPic ArcFace Face Recognition API",
        "model": f"InsightFace {MODEL_NAME} (ArcFace 512-dim)",
        "accuracy": "~99.5% LFW",
        "memory_profile": "512MB RAM friendly",
        "database": "Supabase PostgreSQL" if db.is_postgres() else "SQLite (Local/Ephemeral)",
        "drive_api_configured": bool(os.environ.get("DRIVE_API_KEY", "").strip()),
        "health_check": "/health"
    }

# Pydantic Schemas
class DetectEmbedRequest(BaseModel):
    user_id: Optional[str] = "usr_guest"
    image_base64: Optional[str] = None
    image_path: Optional[str] = None

class MatchRequest(BaseModel):
    user_id: Optional[str] = "usr_guest"
    group_id: str
    target_embeddings: List[List[float]] # Supports 1 to 3 selfies (Front, Left, Right)
    group_photos: List[Dict[str, Any]]
    threshold: Optional[float] = Field(default=0.45, ge=0.0, le=1.0)
    review_threshold: Optional[float] = Field(default=0.38, ge=0.0, le=1.0)

class DriveIndexRequest(BaseModel):
    event_name: Optional[str] = None
    folder_links: Union[List[str], str]
    drive_api_key: Optional[str] = None
    workers: int = Field(default=4, ge=1, le=8)

class ImportFaceItem(BaseModel):
    photo_id: str
    file_name: Optional[str] = ""
    album_id: Optional[str] = ""
    album_name: Optional[str] = ""
    photo_url: str
    face_index: int = 0
    bbox: List[int] = []
    embedding: List[float]

class ImportEmbeddingsRequest(BaseModel):
    event_name: Optional[str] = None
    total_scanned_files: Optional[int] = None
    faces: List[ImportFaceItem]

class ImportPhotoMetaItem(BaseModel):
    file_id: str
    file_name: Optional[str] = ""
    folder_id: Optional[str] = ""
    folder_name: Optional[str] = ""
    face_count: int = 0

class ImportPhotosRequest(BaseModel):
    event_name: Optional[str] = None
    photos: List[ImportPhotoMetaItem]

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "QuickPic-ArcFace-AI-Engine",
        "model": f"InsightFace {MODEL_NAME} (ArcFace + SCRFD)",
        "embedding_dim": 512,
        "accuracy": "~99.5% LFW",
    }

@app.post("/api/v1/faces/detect-and-embed")
async def detect_and_embed(
    req: Optional[DetectEmbedRequest] = None,
    file: Optional[UploadFile] = File(None)
):
    """
    Extracts 512-d normalized ArcFace embedding from an image (file upload, base64, or local path).
    """
    try:
        if file is not None:
            image_bytes = await file.read()
            result = engine.detect_and_embed(image_bytes)
        elif req and req.image_path and os.path.exists(req.image_path):
            result = engine.detect_and_embed(req.image_path)
        elif req and req.image_base64:
            b64_data = req.image_base64
            if "," in b64_data:
                b64_data = b64_data.split(",")[1]
            image_bytes = base64.b64decode(b64_data)
            result = engine.detect_and_embed(image_bytes)
        else:
            raise HTTPException(status_code=400, detail="Must provide an image file, valid image_path, or image_base64")

        return {
            "status": "success",
            "face_count": result["face_count"],
            "embedding": result["embedding"],
            "confidence": result["confidence"],
            "faces": result["faces"],
        }
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Face embedding extraction failed: {str(e)}",
        )

@app.post("/api/v1/faces/match")
def match_faces(req: MatchRequest):
    """
    Calculates Cosine Similarity between target selfie embedding(s) and all photos in the event.
    """
    try:
        results = engine.match_faces_in_group(
            target_embeddings=req.target_embeddings,
            group_photos_embeddings=req.group_photos,
            threshold=req.threshold or 0.45,
            review_threshold=req.review_threshold or 0.38,
        )
        high = results["high_confidence"]
        review = results["review"]
        return {
            "status": "success",
            "group_id": req.group_id,
            "match_count": len(high),
            "review_count": len(review),
            "matches": high,
            "review_matches": review,
        }
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Matching calculation failed: {str(e)}",
        )

@app.post("/api/v1/events/{event_id}/upload-photo")
async def index_event_photo(
    event_id: str,
    photo_id: str = Form(...),
    album_id: str = Form(""),
    album_name: str = Form(""),
    photo_url: str = Form(""),
    file: Optional[UploadFile] = File(None),
    local_path: Optional[str] = Form(None),
):
    """
    Extracts and indexes 512-d ArcFace embeddings into the persistent SQLite event database.
    """
    try:
        if file is not None:
            image_bytes = await file.read()
            saved_filename = f"{event_id}_{photo_id}_{file.filename}"
            saved_path = os.path.join(UPLOADS_DIR, saved_filename)
            with open(saved_path, "wb") as f_out:
                f_out.write(image_bytes)
            final_url = photo_url if photo_url else saved_path
            result = engine.detect_and_embed(image_bytes)
        elif local_path and os.path.exists(local_path):
            final_url = photo_url if photo_url else local_path
            result = engine.detect_and_embed(local_path)
        else:
            raise HTTPException(status_code=400, detail="Either file upload or local_path is required")

        indexed_count = db.save_photo_faces(
            db_path=DB_PATH,
            event_id=event_id,
            photo_id=photo_id,
            photo_url=final_url,
            faces=result["faces"],
            album_id=album_id,
            album_name=album_name,
            track_in_indexed_photos=False,
        )

        return {
            "status": "success",
            "event_id": event_id,
            "photo_id": photo_id,
            "detected_faces": result["face_count"],
            "indexed_faces": indexed_count,
            "photo_url": final_url,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/v1/events/{event_id}/search")
async def search_event(
    event_id: str,
    selfies: List[UploadFile] = File(default=[]),
    selfie_paths: Optional[str] = Form(None),
    threshold: float = Form(0.45),
    review_threshold: float = Form(0.38),
):
    """
    Performs multi-selfie cosine matching against indexed event photos.
    """
    try:
        selfie_embeddings = []
        if selfies:
            for s in selfies:
                b = await s.read()
                res = engine.detect_and_embed(b)
                if res["face_detected"]:
                    selfie_embeddings.append(res["embedding"])

        if selfie_paths:
            for p in selfie_paths.split(","):
                p_clean = p.strip()
                if os.path.exists(p_clean):
                    res = engine.detect_and_embed(p_clean)
                    if res["face_detected"]:
                        selfie_embeddings.append(res["embedding"])

        if not selfie_embeddings:
            return {
                "status": "no_face_detected",
                "matched_photos": [],
                "review_photos": [],
                "message": "No face detected in selfie image. Please retake with frontal face and good lighting."
            }

        rows = db.get_event_faces_for_search(DB_PATH, event_id)

        if not rows:
            return {
                "status": "no_event_photos",
                "matched_photos": [],
                "review_photos": [],
                "message": "No photos have been indexed for this event yet."
            }

        # Build group photos structure for engine
        photo_dict: Dict[str, Dict[str, Any]] = {}
        file_names_map: Dict[str, str] = {}
        for photo_id, album_id, album_name, photo_url, emb_blob, file_name in rows:
            if photo_id not in photo_dict:
                file_names_map[photo_id] = file_name or photo_id
                photo_dict[photo_id] = {
                    "photo_id": photo_id,
                    "album_id": album_id,
                    "album_name": album_name,
                    "url": photo_url,
                    "faces": [],
                }
            emb = np.frombuffer(emb_blob, dtype=np.float32).tolist()
            photo_dict[photo_id]["faces"].append({"embedding": emb})

        results = engine.match_faces_in_group(
            target_embeddings=selfie_embeddings,
            group_photos_embeddings=list(photo_dict.values()),
            threshold=threshold,
            review_threshold=review_threshold,
        )

        def _enrich(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
            for m in items:
                pid = m.get("photo_id", "")
                purl = m.get("photo_url", "")
                fname = file_names_map.get(pid, pid)
                m["file_name"] = fname
                if "drive.google.com" in purl:
                    m["preview_url"] = drive_preview_url(pid, width=1600)
                    m["download_url"] = f"/api/v1/drive/download/{pid}?name={quote(fname)}"
                else:
                    m["preview_url"] = purl
                    m["download_url"] = purl
            return items

        high = _enrich(results["high_confidence"])
        review = _enrich(results["review"])

        return {
            "status": "success",
            "event_id": event_id,
            "scanned_faces": len(rows),
            "selfies_count": len(selfie_embeddings),
            "matched_count": len(high),
            "review_count": len(review),
            "matched_photos": high,
            "review_photos": review,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/v1/events")
def list_events():
    return {"events": db.list_events_summary(DB_PATH)}

@app.get("/api/v1/events/{event_id}/photos")
def list_event_photos(
    event_id: str,
    album: str = Query(default="ALL"),
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=60, ge=1, le=200),
):
    data = db.get_event_all_photos(DB_PATH, event_id, album_name=album, offset=offset, limit=limit)
    for p in data["photos"]:
        pid = p["photo_id"]
        fname = p.get("file_name", pid)
        p["preview_url"] = drive_preview_url(pid, width=1600)
        p["download_url"] = f"/api/v1/drive/download/{pid}?name={quote(fname)}"
    return {
        "event_id": event_id,
        "total": data["total"],
        "offset": offset,
        "limit": limit,
        "albums": data["albums"],
        "photos": data["photos"],
    }

@app.get("/api/v1/drive/download/{file_id}")
def download_drive_image(file_id: str, name: Optional[str] = Query(default=None)):
    """
    Streams the high-res image directly from Google Drive with attachment headers
    so mobile browsers save it straight as a .jpg into the phone gallery/Downloads.
    """
    if not re.fullmatch(r"[a-zA-Z0-9_-]{10,}", file_id):
        raise HTTPException(status_code=400, detail="Invalid file ID")

    api_key = os.environ.get("DRIVE_API_KEY", "").strip()
    img_bytes = fetch_drive_image_bytes(file_id, api_key=api_key, width=2400)
    if not img_bytes:
        raise HTTPException(status_code=404, detail="Image unavailable")

    raw_name = (name or file_id).strip()
    stem, _ = os.path.splitext(raw_name)
    safe_stem = re.sub(r"[^a-zA-Z0-9._-]+", "_", stem).strip("_") or file_id
    filename = f"{safe_stem}.jpg"

    return StreamingResponse(
        io.BytesIO(img_bytes),
        media_type="image/jpeg",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "Content-Length": str(len(img_bytes)),
            "Cache-Control": "public, max-age=86400",
        },
    )

@app.post("/api/v1/events/{event_id}/index-drive")
def start_drive_indexing(event_id: str, req: DriveIndexRequest):
    api_key = (req.drive_api_key or os.environ.get("DRIVE_API_KEY", "")).strip()
    if not api_key:
        raise HTTPException(
            status_code=400,
            detail="Google Drive API key is required. Pass drive_api_key or set DRIVE_API_KEY env var on server.",
        )

    folder_ids = parse_folder_links(req.folder_links)
    if not folder_ids:
        raise HTTPException(status_code=400, detail="No valid Google Drive folder links found.")

    with _jobs_lock:
        existing = _active_index_jobs.get(event_id)
        if existing and existing.get("status") in {"listing", "indexing"}:
            return {"status": "already_running", "event_id": event_id, "job": existing}
        _active_index_jobs[event_id] = {
            "status": "listing",
            "total_files": 0,
            "processed_files": 0,
            "faces_found": 0,
            "message": f"Starting scan across {len(folder_ids)} Drive folder(s)...",
        }

    event_name = (req.event_name or event_id).strip()
    db.upsert_event_status(
        db_path=DB_PATH,
        event_id=event_id,
        event_name=event_name,
        drive_links=folder_ids,
        status="listing",
        message="Scanning Google Drive folders...",
    )

    def _run_bg():
        def _progress(info: Dict[str, Any]):
            with _jobs_lock:
                _active_index_jobs[event_id] = info
            try:
                db.upsert_event_status(
                    db_path=DB_PATH,
                    event_id=event_id,
                    event_name=event_name,
                    status=info.get("status", "indexing"),
                    total_files=info.get("total_files", 0),
                    processed_files=info.get("processed_files", 0),
                    faces_found=info.get("faces_found", 0),
                    message=info.get("message", ""),
                )
            except Exception:
                pass

        try:
            index_drive_folders(
                engine=engine,
                db_path=DB_PATH,
                event_id=event_id,
                folder_links=folder_ids,
                api_key=api_key,
                event_name=event_name,
                workers=req.workers,
                progress_cb=_progress,
            )
        except Exception as exc:
            _progress({
                "status": "error",
                "message": f"Indexing error: {str(exc)}",
                "total_files": 0,
                "processed_files": 0,
                "faces_found": 0,
            })

    threading.Thread(target=_run_bg, daemon=True).start()
    return {
        "status": "started",
        "event_id": event_id,
        "event_name": event_name,
        "folder_count": len(folder_ids),
    }

@app.get("/api/v1/events/{event_id}/index-status")
def get_drive_index_status(event_id: str):
    with _jobs_lock:
        live = _active_index_jobs.get(event_id)

    row = db.get_event_status_row(DB_PATH, event_id)
    stats = db.get_event_stats_summary(DB_PATH, event_id)
    db_photos = stats["photos_indexed"]
    db_faces = stats["faces_indexed"]
    indexed_files = stats["total_scanned_files"]

    if live:
        return {
            **live,
            "event_id": event_id,
            "event_name": row[0] if row else event_id,
            "db_photos_with_faces": db_photos,
            "db_faces": db_faces,
            "db_indexed_files": indexed_files,
        }
    if row:
        return {
            "event_id": event_id,
            "event_name": row[0],
            "status": row[1],
            "total_files": row[2] or 0,
            "processed_files": row[3] or 0,
            "faces_found": row[4] or db_faces,
            "message": row[5] or "",
            "updated_at": str(row[6]) if row[6] is not None else None,
            "db_photos_with_faces": db_photos,
            "db_faces": db_faces,
            "db_indexed_files": indexed_files,
        }
    return {
        "event_id": event_id,
        "status": "idle",
        "total_files": 0,
        "processed_files": 0,
        "faces_found": db_faces,
        "db_photos_with_faces": db_photos,
        "db_faces": db_faces,
        "db_indexed_files": indexed_files,
        "message": "No Drive indexing run yet.",
    }

@app.post("/api/v1/events/{event_id}/import-embeddings")
def import_embeddings(event_id: str, req: ImportEmbeddingsRequest):
    """
    Imports pre-extracted 512-dim embeddings (from fast PC Drive indexer) without sending images.
    """
    if not req.faces:
        return {"status": "success", "imported": 0}

    grouped: Dict[str, Dict[str, Any]] = {}
    for item in req.faces:
        pid = item.photo_id
        if pid not in grouped:
            grouped[pid] = {
                "photo_id": pid,
                "file_name": item.file_name or pid,
                "album_id": item.album_id or "",
                "album_name": item.album_name or "",
                "photo_url": item.photo_url,
                "faces": [],
            }
        grouped[pid]["faces"].append({
            "face_index": item.face_index,
            "bbox": item.bbox,
            "embedding": item.embedding,
        })

    event_name = (req.event_name or event_id).strip()
    db.save_photo_faces_batch(
        db_path=DB_PATH,
        event_id=event_id,
        event_name=event_name,
        items=list(grouped.values()),
    )
    stats = db.get_event_stats_summary(DB_PATH, event_id)
    total_p = stats["photos_indexed"]
    total_f = stats["faces_indexed"]
    total_scanned = req.total_scanned_files or total_p
    db.upsert_event_status(
        db_path=DB_PATH,
        event_id=event_id,
        event_name=event_name,
        status="completed",
        total_files=total_scanned,
        processed_files=total_scanned,
        faces_found=total_f,
        message=f"Synced {total_p} photos with faces ({total_scanned} total scanned, {total_f} faces)",
    )
    return {"status": "success", "imported": len(req.faces), "total_faces": total_f}

@app.post("/api/v1/events/{event_id}/import-photos")
def import_photos_metadata(event_id: str, req: ImportPhotosRequest):
    if not req.photos:
        return {"status": "success", "imported": 0}
    event_name = (req.event_name or event_id).strip()
    cnt = db.save_indexed_photos_metadata(
        db_path=DB_PATH,
        event_id=event_id,
        event_name=event_name,
        photos=[p.model_dump() for p in req.photos],
    )
    stats = db.get_event_stats_summary(DB_PATH, event_id)
    db.upsert_event_status(
        db_path=DB_PATH,
        event_id=event_id,
        event_name=event_name,
        status="completed",
        total_files=stats["total_scanned_files"],
        processed_files=stats["total_scanned_files"],
        faces_found=stats["faces_indexed"],
        message=f"Synced {stats['total_scanned_files']} photos",
    )
    return {"status": "success", "imported": cnt, "total_scanned_files": stats["total_scanned_files"]}

@app.get("/api/v1/events/{event_id}/stats")
def get_stats(event_id: str):
    return db.get_event_stats_summary(DB_PATH, event_id)

@app.delete("/api/v1/events/{event_id}")
def clear_event(event_id: str):
    deleted = db.delete_event_data(DB_PATH, event_id)
    return {"status": "success", "deleted_faces": deleted}

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
