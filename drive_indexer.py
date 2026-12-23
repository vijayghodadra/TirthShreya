import os
import re
import json
import time
import threading
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict, Any, Optional, Callable, Generator, Tuple

import numpy as np
import requests

import db

DRIVE_FILES_URL = "https://www.googleapis.com/drive/v3/files"
FOLDER_MIME = "application/vnd.google-apps.folder"
RAW_EXTENSIONS = {
    ".cr3", ".cr2", ".nef", ".arw", ".dng", ".raf", ".rw2", ".orf", ".pef", ".srw", ".raw"
}

_thread_local = threading.local()


def _get_http_session() -> requests.Session:
    session = getattr(_thread_local, "session", None)
    if session is None:
        session = requests.Session()
        adapter = requests.adapters.HTTPAdapter(pool_connections=16, pool_maxsize=16)
        session.mount("https://", adapter)
        session.mount("http://", adapter)
        _thread_local.session = session
    return session


def extract_folder_id(link_or_id: str) -> Optional[str]:
    """Extracts Google Drive folder ID from a share URL or bare folder ID."""
    text = (link_or_id or "").strip()
    if not text:
        return None
    m = re.search(r"folders/([a-zA-Z0-9_-]{10,})", text)
    if m:
        return m.group(1)
    m2 = re.search(r"[?&]id=([a-zA-Z0-9_-]{10,})", text)
    if m2:
        return m2.group(1)
    if re.fullmatch(r"[a-zA-Z0-9_-]{15,}", text):
        return text
    return None


def parse_folder_links(raw_links: Any) -> List[str]:
    """Parses folder links from a list or whitespace/comma-separated string, deduplicated."""
    if isinstance(raw_links, str):
        parts = re.split(r"[\s,;]+", raw_links.strip())
    elif isinstance(raw_links, list):
        parts = [str(x).strip() for x in raw_links]
    else:
        parts = []

    seen = set()
    folder_ids: List[str] = []
    for p in parts:
        fid = extract_folder_id(p)
        if fid and fid not in seen:
            seen.add(fid)
            folder_ids.append(fid)
    return folder_ids


def drive_preview_url(file_id: str, width: int = 1600) -> str:
    return f"https://drive.google.com/thumbnail?id={file_id}&sz=w{width}"


def drive_download_url(file_id: str) -> str:
    return f"https://drive.google.com/uc?export=download&id={file_id}"


def get_folder_name(folder_id: str, api_key: str) -> str:
    try:
        r = _get_http_session().get(
            f"{DRIVE_FILES_URL}/{folder_id}",
            params={"fields": "name", "supportsAllDrives": "true", "key": api_key},
            timeout=15,
        )
        if r.ok:
            return r.json().get("name") or folder_id
    except Exception:
        pass
    return folder_id


def _classify_image(file_info: Dict[str, Any]) -> Optional[str]:
    """Returns 'web', 'raw', or None if not an image."""
    mime = str(file_info.get("mimeType", "")).lower()
    if not mime.startswith("image/"):
        return None
    name = str(file_info.get("name", "")).lower()
    _, ext = os.path.splitext(name)
    return "raw" if ext in RAW_EXTENSIONS else "web"


def list_images_recursive(
    root_folder_id: str,
    api_key: str,
    max_depth: int = 4,
    include_raw: bool = True,
) -> Generator[Dict[str, str], None, None]:
    """
    Recursively yields image metadata dicts across a Drive folder and all nested subfolders.
    Marks each item with kind ('web' or 'raw') so duplicate RAW+JPEG pairs can be deduplicated.
    """
    session = _get_http_session()
    queue: List[Tuple[str, str, int]] = [(root_folder_id, get_folder_name(root_folder_id, api_key), 0)]
    visited_folders = {root_folder_id}

    while queue:
        current_fid, folder_label, depth = queue.pop(0)
        page_token: Optional[str] = None

        while True:
            params: Dict[str, Any] = {
                "q": f"'{current_fid}' in parents and trashed=false",
                "fields": "nextPageToken, files(id, name, mimeType, size)",
                "pageSize": 1000,
                "supportsAllDrives": "true",
                "includeItemsFromAllDrives": "true",
                "key": api_key,
            }
            if page_token:
                params["pageToken"] = page_token

            resp = session.get(DRIVE_FILES_URL, params=params, timeout=30)
            resp.raise_for_status()
            data = resp.json()

            for item in data.get("files", []):
                if item.get("mimeType") == FOLDER_MIME:
                    sub_id = item.get("id")
                    if sub_id and sub_id not in visited_folders and depth < max_depth:
                        visited_folders.add(sub_id)
                        sub_name = item.get("name") or sub_id
                        queue.append((sub_id, f"{folder_label} / {sub_name}", depth + 1))
                else:
                    kind = _classify_image(item)
                    if kind == "web" or (kind == "raw" and include_raw):
                        yield {
                            "file_id": item["id"],
                            "file_name": item.get("name", item["id"]),
                            "folder_id": current_fid,
                            "folder_name": folder_label,
                            "size": str(item.get("size", "0")),
                            "kind": kind,
                        }

            page_token = data.get("nextPageToken")
            if not page_token:
                break


def fetch_drive_image_bytes(
    file_id: str,
    api_key: str,
    width: int = 1600,
    file_size_bytes: int = 0,
) -> Optional[bytes]:
    """
    Fetches an image purely into memory (never saved to disk).
    Uses Google Drive's resized JPEG endpoint first (~200-350KB vs 7-15MB originals),
    and falls back to Drive API media download if needed.
    """
    session = _get_http_session()

    try:
        r = session.get(drive_preview_url(file_id, width=width), timeout=25)
        ctype = r.headers.get("content-type", "").lower()
        if r.status_code == 200 and r.content and "image" in ctype:
            return r.content
    except Exception:
        pass

    if api_key and (file_size_bytes == 0 or file_size_bytes <= 18 * 1024 * 1024):
        try:
            r2 = session.get(
                f"{DRIVE_FILES_URL}/{file_id}",
                params={"alt": "media", "supportsAllDrives": "true", "key": api_key},
                timeout=45,
            )
            if r2.status_code == 200 and r2.content:
                return r2.content
        except Exception:
            pass

    return None


def index_drive_folders(
    engine: Any,
    db_path: str,
    event_id: str,
    folder_links: List[str],
    api_key: str,
    event_name: str = "",
    workers: int = 4,
    image_width: int = 1600,
    progress_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """
    Lists all images across given Google Drive folders (recursively), downloads each photo
    purely into RAM, extracts 512-dim ArcFace embeddings, and stores only file_id + vectors
    in the database (SQLite or Supabase Postgres). Resumable: already-indexed file_ids are skipped.
    """
    folder_ids = parse_folder_links(folder_links)
    if not folder_ids:
        raise ValueError("No valid Google Drive folder links or IDs provided.")
    if not api_key:
        raise ValueError("Google Drive API key is required (set DRIVE_API_KEY env var or pass api_key).")

    already_indexed = db.get_indexed_file_ids(db_path, event_id)

    raw_items: List[Dict[str, str]] = []
    web_stems = set()
    all_images: List[Dict[str, str]] = []
    seen_file_ids = set()

    for idx, fid in enumerate(folder_ids, start=1):
        if progress_cb:
            progress_cb({
                "status": "listing",
                "message": f"Scanning Drive folder {idx}/{len(folder_ids)}...",
                "total_files": len(all_images),
                "processed_files": 0,
                "faces_found": 0,
            })
        for img_meta in list_images_recursive(fid, api_key, include_raw=True):
            file_id = img_meta["file_id"]
            if file_id in seen_file_ids:
                continue
            seen_file_ids.add(file_id)
            stem, _ = os.path.splitext(img_meta["file_name"].lower())
            if img_meta.get("kind") == "raw":
                raw_items.append(img_meta)
            else:
                web_stems.add(stem)
                all_images.append(img_meta)

    # Include RAW files ONLY if there is no matching JPG/web version (avoids RAW+JPEG duplicates)
    for raw_meta in raw_items:
        stem, _ = os.path.splitext(raw_meta["file_name"].lower())
        if stem not in web_stems:
            all_images.append(raw_meta)

    pending_images = [img for img in all_images if img["file_id"] not in already_indexed]
    total_files = len(all_images)
    skipped_count = total_files - len(pending_images)

    stats = {
        "status": "indexing",
        "total_files": total_files,
        "processed_files": skipped_count,
        "skipped_already_indexed": skipped_count,
        "faces_found": 0,
        "failed_files": 0,
        "message": f"Found {total_files} images ({skipped_count} already indexed). Processing {len(pending_images)}...",
    }
    if progress_cb:
        progress_cb(dict(stats))

    inference_lock = threading.Lock()
    batch_buffer: List[Dict[str, Any]] = []

    def _process_one(img_meta: Dict[str, str]) -> Tuple[Dict[str, str], Optional[Dict[str, Any]]]:
        fid = img_meta["file_id"]
        try:
            fsize = int(img_meta.get("size") or 0)
        except ValueError:
            fsize = 0

        try:
            img_bytes = fetch_drive_image_bytes(fid, api_key=api_key, width=image_width, file_size_bytes=fsize)
            if not img_bytes:
                return img_meta, None

            with inference_lock:
                result = engine.detect_and_embed(img_bytes)
            return img_meta, result
        except Exception as exc:
            print(f"Skipping {img_meta.get('file_name', fid)}: {exc}", flush=True)
            return img_meta, None

    def _flush_batch():
        if not batch_buffer:
            return
        db.save_photo_faces_batch(
            db_path=db_path,
            event_id=event_id,
            event_name=event_name or event_id,
            items=list(batch_buffer),
        )
        batch_buffer.clear()

    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        futures = [executor.submit(_process_one, meta) for meta in pending_images]
        for future in as_completed(futures):
            img_meta, result = future.result()
            fid = img_meta["file_id"]
            stats["processed_files"] += 1

            if result is None:
                stats["failed_files"] += 1
            else:
                faces = result.get("faces", [])
                stats["faces_found"] += len(faces)
                batch_buffer.append({
                    "photo_id": fid,
                    "file_name": img_meta["file_name"],
                    "album_id": img_meta["folder_id"],
                    "album_name": img_meta["folder_name"],
                    "photo_url": drive_preview_url(fid, width=image_width),
                    "faces": faces,
                })
                if len(batch_buffer) >= 25:
                    _flush_batch()

            if progress_cb and (
                stats["processed_files"] % 10 == 0 or stats["processed_files"] == total_files
            ):
                stats["message"] = (
                    f"Indexed {stats['processed_files']}/{total_files} photos "
                    f"({stats['faces_found']} faces found)"
                )
                progress_cb(dict(stats))

    _flush_batch()

    stats["status"] = "completed"
    stats["message"] = (
        f"Done! {stats['processed_files']}/{total_files} photos indexed, "
        f"{stats['faces_found']} new faces stored (0 photos saved on disk)."
    )
    if progress_cb:
        progress_cb(dict(stats))
    return stats


def push_event_to_server(
    db_path: str,
    event_id: str,
    server_url: str,
    event_name: str = "",
    batch_size: int = 250,
    clear_remote: bool = False,
) -> Dict[str, Any]:
    """
    Uploads only extracted 512-dim embeddings + Drive file IDs from DB
    to a remote QuickPic FastAPI server (e.g., https://kwickpic.onrender.com).
    """
    base = server_url.rstrip("/")
    rows = db.get_faces_for_export(db_path, event_id)
    local_stats = db.get_event_stats_summary(db_path, event_id)
    total_scanned = local_stats.get("total_scanned_files") or local_stats.get("photos_indexed") or 0

    if clear_remote:
        requests.delete(f"{base}/api/v1/events/{event_id}", timeout=30)

    # Group by photo_id so all faces of a single photo stay in the same batch
    by_photo: Dict[str, List[Dict[str, Any]]] = {}
    for photo_id, album_id, album_name, photo_url, face_idx, bbox_str, emb_blob, file_name in rows:
        emb_list = np.frombuffer(emb_blob, dtype=np.float32).tolist()
        by_photo.setdefault(photo_id, []).append(
            {
                "photo_id": photo_id,
                "file_name": file_name,
                "album_id": album_id or "",
                "album_name": album_name or "",
                "photo_url": photo_url,
                "face_index": face_idx,
                "bbox": json.loads(bbox_str) if bbox_str else [],
                "embedding": emb_list,
            }
        )

    batches: List[List[Dict[str, Any]]] = []
    cur_batch: List[Dict[str, Any]] = []
    for face_group in by_photo.values():
        if cur_batch and len(cur_batch) + len(face_group) > batch_size:
            batches.append(cur_batch)
            cur_batch = []
        cur_batch.extend(face_group)
    if cur_batch:
        batches.append(cur_batch)

    total_sent = 0
    for records in batches:
        last_err: Optional[Exception] = None
        for attempt in range(3):
            try:
                resp = requests.post(
                    f"{base}/api/v1/events/{event_id}/import-embeddings",
                    json={
                        "event_name": event_name or event_id,
                        "total_scanned_files": total_scanned,
                        "faces": records,
                    },
                    timeout=120,
                )
                resp.raise_for_status()
                last_err = None
                break
            except Exception as exc:
                last_err = exc
                time.sleep(3 * (attempt + 1))
        if last_err is not None:
            raise last_err
        total_sent += len(records)
        print(f"Synced {total_sent}/{len(rows)} face embeddings -> {base}", flush=True)

    # Also sync full photo index metadata (so non-face photos appear in All Photos gallery)
    all_meta = db.get_indexed_photos_for_export(db_path, event_id)
    for i in range(0, len(all_meta), 500):
        chunk = all_meta[i : i + 500]
        payload = [
            {
                "file_id": r[0],
                "file_name": r[1],
                "folder_id": r[2],
                "folder_name": r[3],
                "face_count": r[4],
            }
            for r in chunk
        ]
        requests.post(
            f"{base}/api/v1/events/{event_id}/import-photos",
            json={"event_name": event_name or event_id, "photos": payload},
            timeout=120,
        ).raise_for_status()

    return {"event_id": event_id, "synced_faces": total_sent, "synced_photos": len(all_meta), "server": base}


def augment_side_faces(
    engine: Any,
    db_path: str,
    event_id: str,
    event_name: str,
    api_key: str,
    workers: int = 6,
    image_width: int = 1600,
) -> Dict[str, Any]:
    """
    Runs a higher-resolution (960x960, lower detection threshold) pass over already-indexed
    photos and appends any newly discovered side-angle or smaller faces without overwriting
    existing 640x640 detections.
    """
    from face_engine import FaceRecognitionEngine

    all_photos = db.get_indexed_photos_for_export(db_path, event_id)
    existing_rows = db.get_faces_for_export(db_path, event_id)
    existing_by_photo: Dict[str, List[Dict[str, Any]]] = {}
    for pid, aid, aname, purl, fidx, bbox_str, emb_blob, fname in existing_rows:
        existing_by_photo.setdefault(pid, []).append({
            "face_index": fidx,
            "bbox": json.loads(bbox_str) if bbox_str else [],
            "embedding": np.frombuffer(emb_blob, dtype=np.float32).tolist(),
        })

    inference_lock = threading.Lock()
    batch_buffer: List[Dict[str, Any]] = []
    stats = {"total": len(all_photos), "processed": 0, "updated_photos": 0, "new_faces_added": 0, "failed": 0}

    def _check_one(row: Tuple[str, str, str, str, int]):
        fid, fname, folder_id, folder_name, _ = row
        try:
            img_bytes = fetch_drive_image_bytes(fid, api_key=api_key, width=image_width)
            if not img_bytes:
                return row, None
            with inference_lock:
                res = engine.detect_and_embed(img_bytes, min_face_size=24, min_det_score=0.35)
            return row, res
        except Exception:
            return row, None

    def _flush():
        if not batch_buffer:
            return
        db.save_photo_faces_batch(db_path, event_id, event_name or event_id, list(batch_buffer))
        batch_buffer.clear()

    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        futures = [executor.submit(_check_one, r) for r in all_photos]
        for fut in as_completed(futures):
            row, res = fut.result()
            fid, fname, folder_id, folder_name, _ = row
            stats["processed"] += 1
            if res is None:
                stats["failed"] += 1
            else:
                cur_faces = existing_by_photo.get(fid, [])
                cur_boxes = [f["bbox"] for f in cur_faces if len(f.get("bbox", [])) == 4]
                added = 0
                for nf in res.get("faces", []):
                    nb = nf.get("bbox", [])
                    if len(nb) != 4:
                        continue
                    if all(FaceRecognitionEngine.bbox_iou(nb, ob) < 0.35 for ob in cur_boxes):
                        cur_faces.append({
                            "face_index": len(cur_faces),
                            "bbox": nb,
                            "embedding": nf["embedding"],
                        })
                        cur_boxes.append(nb)
                        added += 1
                if added > 0:
                    stats["updated_photos"] += 1
                    stats["new_faces_added"] += added
                    batch_buffer.append({
                        "photo_id": fid,
                        "file_name": fname,
                        "album_id": folder_id,
                        "album_name": folder_name,
                        "photo_url": drive_preview_url(fid, width=image_width),
                        "faces": cur_faces,
                    })
                    if len(batch_buffer) >= 25:
                        _flush()

            if stats["processed"] % 50 == 0 or stats["processed"] == stats["total"]:
                print(
                    f"[side-pass] {stats['processed']}/{stats['total']} photos | "
                    f"+{stats['new_faces_added']} new side faces in {stats['updated_photos']} photos",
                    flush=True,
                )

    _flush()
    return stats


def _main_cli():
    parser = argparse.ArgumentParser(description="QuickPic Zero-Storage Google Drive Face Indexer")
    parser.add_argument("--event-id", default="wedding_main", help="Event identifier (e.g. wedding_main)")
    parser.add_argument("--event-name", default="Wedding Photos", help="Display title for guests")
    parser.add_argument("--api-key", default=os.environ.get("DRIVE_API_KEY", ""), help="Google Drive API Key")
    parser.add_argument("--links-file", default="drive_links.txt", help="Text file with Drive folder links")
    parser.add_argument("--workers", type=int, default=4, help="Parallel download threads")
    parser.add_argument("--push-to", default="", help="Optional remote server URL to sync embeddings (e.g. https://kwickpic.onrender.com)")
    parser.add_argument("--clear-remote", action="store_true", help="Clear existing remote event faces before pushing")
    parser.add_argument("--augment-side-faces", action="store_true", help="Run high-res 960x960 side-face pass over indexed photos")
    args = parser.parse_args()

    if not os.path.exists(args.links_file):
        raise FileNotFoundError(f"Links file not found: {args.links_file}")

    with open(args.links_file, "r", encoding="utf-8") as f:
        links = [line.strip() for line in f if line.strip() and not line.strip().startswith("#")]

    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(base_dir, "data")
    os.makedirs(data_dir, exist_ok=True)
    db_path = os.path.join(data_dir, "quickpic_faces.db")

    from face_engine import FaceRecognitionEngine

    db.init_db(db_path)
    model_name = os.environ.get("MODEL_NAME", "buffalo_sc")

    if args.augment_side_faces:
        engine_hi = FaceRecognitionEngine(model_name=model_name, ctx_id=0, det_size=(960, 960))
        start = time.time()
        side_res = augment_side_faces(
            engine=engine_hi,
            db_path=db_path,
            event_id=args.event_id,
            event_name=args.event_name,
            api_key=args.api_key,
            workers=args.workers,
        )
        print(f"\nSide-face pass completed in {round(time.time() - start, 1)}s -> {side_res}", flush=True)
        if args.push_to:
            sync_res = push_event_to_server(
                db_path=db_path,
                event_id=args.event_id,
                server_url=args.push_to,
                event_name=args.event_name,
                batch_size=450,
                clear_remote=args.clear_remote,
            )
            print("Sync complete:", sync_res, flush=True)
        return

    engine = FaceRecognitionEngine(model_name=model_name, ctx_id=0, det_size=(640, 640))

    start = time.time()
    last_print = [0.0]

    def on_progress(info: Dict[str, Any]):
        now = time.time()
        if info.get("status") == "completed" or now - last_print[0] >= 2.0:
            print(f"[{info.get('status')}] {info.get('message')}", flush=True)
            last_print[0] = now

    db.upsert_event_status(
        db_path=db_path,
        event_id=args.event_id,
        event_name=args.event_name,
        drive_links=links,
        status="indexing",
        message="Starting Drive scan...",
    )

    res = index_drive_folders(
        engine=engine,
        db_path=db_path,
        event_id=args.event_id,
        folder_links=links,
        api_key=args.api_key,
        event_name=args.event_name,
        workers=args.workers,
        progress_cb=on_progress,
    )

    ev_stats = db.get_event_stats_summary(db_path, args.event_id)
    db.upsert_event_status(
        db_path=db_path,
        event_id=args.event_id,
        event_name=args.event_name,
        status="completed",
        total_files=res["total_files"],
        processed_files=res["processed_files"],
        faces_found=ev_stats["faces_indexed"],
        message=res["message"],
    )

    elapsed = round(time.time() - start, 1)
    print(f"\nCompleted in {elapsed}s -> {res}")

    if args.push_to:
        print(f"\nSyncing face embeddings to {args.push_to}...")
        sync_res = push_event_to_server(
            db_path=db_path,
            event_id=args.event_id,
            server_url=args.push_to,
            event_name=args.event_name,
            clear_remote=args.clear_remote,
        )
        print("Sync complete:", sync_res)


if __name__ == "__main__":
    _main_cli()
