import os
import json
import sqlite3
import threading
from typing import List, Dict, Any, Optional, Set, Tuple

import numpy as np

try:
    import psycopg2
    from psycopg2.extras import execute_values
except ImportError:
    psycopg2 = None
    execute_values = None

_cache_lock = threading.Lock()
_cache_ready = False


def get_database_url() -> str:
    url = os.environ.get("DATABASE_URL", "").strip()
    if url.startswith("postgres://"):
        url = "postgresql://" + url[len("postgres://"):]
    return url


def is_postgres() -> bool:
    return bool(get_database_url())


def is_cache_ready() -> bool:
    return _cache_ready


def _connect(db_path: str, use_pg: bool):
    if use_pg:
        db_url = get_database_url()
        if psycopg2 is None:
            raise RuntimeError("psycopg2-binary is required when DATABASE_URL is set")
        if "sslmode=" in db_url:
            return psycopg2.connect(db_url)
        return psycopg2.connect(db_url, sslmode="require")
    return sqlite3.connect(db_path, check_same_thread=False)


def _read_target(db_path: str) -> Tuple[Any, bool]:
    """Reads from fast local SQLite cache when warmed, saving Supabase Egress and latency."""
    use_pg = is_postgres() and not _cache_ready
    return _connect(db_path, use_pg), use_pg


def _write_targets() -> List[bool]:
    """Writes to Postgres (source of truth) + local SQLite cache mirror when Postgres is active."""
    return [True, False] if is_postgres() else [False]


def _init_schema_for_target(db_path: str, use_pg: bool) -> None:
    if not use_pg:
        os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
    conn = _connect(db_path, use_pg)
    cur = conn.cursor()

    id_col = "SERIAL PRIMARY KEY" if use_pg else "INTEGER PRIMARY KEY AUTOINCREMENT"
    blob_col = "BYTEA" if use_pg else "BLOB"

    cur.execute(
        f"""
        CREATE TABLE IF NOT EXISTS face_embeddings (
            id {id_col},
            event_id TEXT NOT NULL,
            photo_id TEXT NOT NULL,
            album_id TEXT,
            album_name TEXT,
            photo_url TEXT NOT NULL,
            face_index INTEGER NOT NULL,
            bbox TEXT,
            embedding {blob_col} NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS indexed_photos (
            event_id TEXT NOT NULL,
            file_id TEXT NOT NULL,
            file_name TEXT,
            folder_id TEXT,
            folder_name TEXT,
            face_count INTEGER DEFAULT 0,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (event_id, file_id)
        )
        """
    )
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS events (
            event_id TEXT PRIMARY KEY,
            event_name TEXT NOT NULL,
            drive_links_json TEXT,
            status TEXT DEFAULT 'ready',
            total_files INTEGER DEFAULT 0,
            processed_files INTEGER DEFAULT 0,
            faces_found INTEGER DEFAULT 0,
            message TEXT DEFAULT '',
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    cur.execute("CREATE INDEX IF NOT EXISTS idx_event_id ON face_embeddings (event_id)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_photo_id ON face_embeddings (photo_id)")
    conn.commit()
    conn.close()


def init_db(db_path: str) -> None:
    for use_pg in _write_targets():
        _init_schema_for_target(db_path, use_pg)


def sync_postgres_to_local_cache(db_path: str) -> bool:
    """
    Warms the local SQLite mirror from Supabase PostgreSQL once per server boot.
    Eliminates repeated 50MB+ Postgres downloads on every guest selfie search.
    """
    global _cache_ready
    if not is_postgres():
        return False

    with _cache_lock:
        try:
            _init_schema_for_target(db_path, False)
            pg_conn = _connect(db_path, True)
            pg_cur = pg_conn.cursor()
            sq_conn = _connect(db_path, False)
            sq_cur = sq_conn.cursor()

            pg_cur.execute("SELECT COUNT(*) FROM face_embeddings")
            pg_faces = pg_cur.fetchone()[0]
            pg_cur.execute("SELECT COUNT(*) FROM indexed_photos")
            pg_photos = pg_cur.fetchone()[0]

            sq_cur.execute("SELECT COUNT(*) FROM face_embeddings")
            sq_faces = sq_cur.fetchone()[0]
            sq_cur.execute("SELECT COUNT(*) FROM indexed_photos")
            sq_photos = sq_cur.fetchone()[0]

            if sq_faces == pg_faces and sq_photos == pg_photos and (pg_faces > 0 or pg_photos > 0):
                _cache_ready = True
                pg_conn.close()
                sq_conn.close()
                return True

            print(f"Warming local cache from Supabase ({pg_photos} photos, {pg_faces} faces)...", flush=True)
            sq_cur.execute("DELETE FROM face_embeddings")
            sq_cur.execute("DELETE FROM indexed_photos")
            sq_cur.execute("DELETE FROM events")

            pg_cur.execute(
                "SELECT event_id, event_name, drive_links_json, status, total_files, processed_files, faces_found, message, updated_at FROM events"
            )
            ev_rows = [
                (r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], str(r[8]) if r[8] is not None else None)
                for r in pg_cur.fetchall()
            ]
            if ev_rows:
                sq_cur.executemany(
                    "INSERT INTO events (event_id, event_name, drive_links_json, status, total_files, processed_files, faces_found, message, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    ev_rows,
                )

            pg_cur.execute(
                "SELECT event_id, file_id, file_name, folder_id, folder_name, face_count FROM indexed_photos"
            )
            while True:
                chunk = pg_cur.fetchmany(2000)
                if not chunk:
                    break
                sq_cur.executemany(
                    "INSERT INTO indexed_photos (event_id, file_id, file_name, folder_id, folder_name, face_count) VALUES (?, ?, ?, ?, ?, ?)",
                    chunk,
                )

            pg_cur.execute(
                "SELECT event_id, photo_id, album_id, album_name, photo_url, face_index, bbox, embedding FROM face_embeddings"
            )
            while True:
                chunk = pg_cur.fetchmany(2000)
                if not chunk:
                    break
                sq_cur.executemany(
                    "INSERT INTO face_embeddings (event_id, photo_id, album_id, album_name, photo_url, face_index, bbox, embedding) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    [(r[0], r[1], r[2], r[3], r[4], r[5], r[6], bytes(r[7])) for r in chunk],
                )

            sq_conn.commit()
            pg_conn.close()
            sq_conn.close()
            _cache_ready = True
            print("Supabase local cache warm complete!", flush=True)
            return True
        except Exception as exc:
            print(f"Supabase cache warm skipped: {exc}", flush=True)
            return False


def get_indexed_file_ids(db_path: str, event_id: str) -> Set[str]:
    conn, use_pg = _read_target(db_path)
    cur = conn.cursor()
    p = "%s" if use_pg else "?"
    cur.execute(f"SELECT file_id FROM indexed_photos WHERE event_id = {p}", (event_id,))
    ids = {row[0] for row in cur.fetchall()}
    conn.close()
    return ids


def save_photo_faces(
    db_path: str,
    event_id: str,
    photo_id: str,
    photo_url: str,
    faces: List[Dict[str, Any]],
    album_id: str = "",
    album_name: str = "",
    file_name: Optional[str] = None,
    track_in_indexed_photos: bool = True,
) -> int:
    inserted = 0
    for use_pg in _write_targets():
        conn = _connect(db_path, use_pg)
        cur = conn.cursor()
        p = "%s" if use_pg else "?"

        cur.execute(
            f"DELETE FROM face_embeddings WHERE event_id = {p} AND photo_id = {p}",
            (event_id, photo_id),
        )

        count = 0
        for idx, f in enumerate(faces):
            emb_bytes = np.array(f["embedding"], dtype=np.float32).tobytes()
            emb_param: Any = psycopg2.Binary(emb_bytes) if use_pg else emb_bytes
            cur.execute(
                f"""
                INSERT INTO face_embeddings
                (event_id, photo_id, album_id, album_name, photo_url, face_index, bbox, embedding)
                VALUES ({p}, {p}, {p}, {p}, {p}, {p}, {p}, {p})
                """,
                (
                    event_id,
                    photo_id,
                    album_id,
                    album_name,
                    photo_url,
                    idx,
                    json.dumps(f.get("bbox", [])),
                    emb_param,
                ),
            )
            count += 1
        inserted = count

        if track_in_indexed_photos:
            cur.execute(
                f"""
                INSERT INTO indexed_photos
                (event_id, file_id, file_name, folder_id, folder_name, face_count)
                VALUES ({p}, {p}, {p}, {p}, {p}, {p})
                ON CONFLICT (event_id, file_id) DO UPDATE SET
                    file_name = EXCLUDED.file_name,
                    folder_id = EXCLUDED.folder_id,
                    folder_name = EXCLUDED.folder_name,
                    face_count = EXCLUDED.face_count
                """,
                (event_id, photo_id, file_name or photo_id, album_id, album_name, len(faces)),
            )

        conn.commit()
        conn.close()
    return inserted


def save_photo_faces_batch(
    db_path: str,
    event_id: str,
    event_name: str,
    items: List[Dict[str, Any]],
) -> Tuple[int, int]:
    """
    Fast transactional batch write used by Drive indexer flush and /import-embeddings.
    """
    if not items:
        return 0, 0

    photo_ids = [it["photo_id"] for it in items]
    res_photos, res_faces = 0, 0

    for use_pg in _write_targets():
        conn = _connect(db_path, use_pg)
        cur = conn.cursor()
        p = "%s" if use_pg else "?"

        cur.execute(
            f"""
            INSERT INTO events (event_id, event_name, status, message, updated_at)
            VALUES ({p}, {p}, 'completed', 'Synced embeddings', CURRENT_TIMESTAMP)
            ON CONFLICT (event_id) DO UPDATE SET
                event_name = EXCLUDED.event_name,
                updated_at = CURRENT_TIMESTAMP
            """,
            (event_id, event_name or event_id),
        )

        if use_pg:
            cur.execute(
                "DELETE FROM face_embeddings WHERE event_id = %s AND photo_id = ANY(%s)",
                (event_id, photo_ids),
            )
        else:
            for j in range(0, len(photo_ids), 500):
                sub = photo_ids[j : j + 500]
                placeholders = ",".join("?" for _ in sub)
                cur.execute(
                    f"DELETE FROM face_embeddings WHERE event_id = ? AND photo_id IN ({placeholders})",
                    [event_id, *sub],
                )

        face_rows = []
        indexed_rows = []
        for it in items:
            pid = it["photo_id"]
            aid = it.get("album_id") or ""
            aname = it.get("album_name") or ""
            purl = it["photo_url"]
            fname = it.get("file_name") or pid
            faces = it.get("faces", [])

            for idx, f in enumerate(faces):
                emb_bytes = np.array(f["embedding"], dtype=np.float32).tobytes()
                emb_val: Any = psycopg2.Binary(emb_bytes) if use_pg else emb_bytes
                face_rows.append(
                    (
                        event_id,
                        pid,
                        aid,
                        aname,
                        purl,
                        f.get("face_index", idx),
                        json.dumps(f.get("bbox", [])),
                        emb_val,
                    )
                )
            indexed_rows.append((event_id, pid, fname, aid, aname, len(faces)))

        if face_rows:
            if use_pg and execute_values is not None:
                execute_values(
                    cur,
                    """
                    INSERT INTO face_embeddings
                    (event_id, photo_id, album_id, album_name, photo_url, face_index, bbox, embedding)
                    VALUES %s
                    """,
                    face_rows,
                )
            else:
                cur.executemany(
                    f"""
                    INSERT INTO face_embeddings
                    (event_id, photo_id, album_id, album_name, photo_url, face_index, bbox, embedding)
                    VALUES ({p}, {p}, {p}, {p}, {p}, {p}, {p}, {p})
                    """,
                    face_rows,
                )

        if indexed_rows:
            if use_pg and execute_values is not None:
                execute_values(
                    cur,
                    """
                    INSERT INTO indexed_photos
                    (event_id, file_id, file_name, folder_id, folder_name, face_count)
                    VALUES %s
                    ON CONFLICT (event_id, file_id) DO UPDATE SET
                        file_name = EXCLUDED.file_name,
                        folder_id = EXCLUDED.folder_id,
                        folder_name = EXCLUDED.folder_name,
                        face_count = EXCLUDED.face_count
                    """,
                    indexed_rows,
                )
            else:
                cur.executemany(
                    f"""
                    INSERT INTO indexed_photos
                    (event_id, file_id, file_name, folder_id, folder_name, face_count)
                    VALUES ({p}, {p}, {p}, {p}, {p}, {p})
                    ON CONFLICT (event_id, file_id) DO UPDATE SET
                        file_name = EXCLUDED.file_name,
                        folder_id = EXCLUDED.folder_id,
                        folder_name = EXCLUDED.folder_name,
                        face_count = EXCLUDED.face_count
                    """,
                    indexed_rows,
                )

        conn.commit()
        conn.close()
        res_photos, res_faces = len(indexed_rows), len(face_rows)

    return res_photos, res_faces


def upsert_event_status(
    db_path: str,
    event_id: str,
    event_name: Optional[str] = None,
    drive_links: Optional[List[str]] = None,
    status: str = "ready",
    total_files: Optional[int] = None,
    processed_files: Optional[int] = None,
    faces_found: Optional[int] = None,
    message: str = "",
) -> None:
    for use_pg in _write_targets():
        conn = _connect(db_path, use_pg)
        cur = conn.cursor()
        p = "%s" if use_pg else "?"

        cur.execute(
            f"""
            INSERT INTO events (event_id, event_name, drive_links_json, status, total_files, processed_files, faces_found, message, updated_at)
            VALUES ({p}, {p}, {p}, {p}, {p}, {p}, {p}, {p}, CURRENT_TIMESTAMP)
            ON CONFLICT (event_id) DO UPDATE SET
                event_name = COALESCE({p}, events.event_name),
                drive_links_json = COALESCE({p}, events.drive_links_json),
                status = EXCLUDED.status,
                total_files = COALESCE({p}, events.total_files),
                processed_files = COALESCE({p}, events.processed_files),
                faces_found = COALESCE({p}, events.faces_found),
                message = EXCLUDED.message,
                updated_at = CURRENT_TIMESTAMP
            """,
            (
                event_id,
                event_name or event_id,
                json.dumps(drive_links) if drive_links is not None else None,
                status,
                total_files or 0,
                processed_files or 0,
                faces_found or 0,
                message,
                event_name,
                json.dumps(drive_links) if drive_links is not None else None,
                total_files,
                processed_files,
                faces_found,
            ),
        )
        conn.commit()
        conn.close()


def search_event_streaming(
    db_path: str,
    event_id: str,
    target_embeddings: List[List[float]],
    threshold: float = 0.45,
    review_threshold: float = 0.38,
    chunk_size: int = 2000,
) -> Dict[str, Any]:
    """
    Low-memory vectorized Cosine Similarity search streaming DB rows in fixed chunks.
    Reads from local SQLite mirror when warmed (~0.3s, 0 Supabase Egress).
    """
    if not target_embeddings:
        return {"scanned_faces": 0, "high_confidence": [], "review": []}

    target_mat = np.array(target_embeddings, dtype=np.float32)  # (S, 512)
    norms = np.linalg.norm(target_mat, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    target_mat = target_mat / norms

    conn, use_pg = _read_target(db_path)
    cur = conn.cursor()
    p = "%s" if use_pg else "?"
    cur.execute(
        f"""
        SELECT photo_id, album_id, album_name, photo_url, embedding
        FROM face_embeddings
        WHERE event_id = {p}
        """,
        (event_id,),
    )

    scanned_faces = 0
    best_by_photo: Dict[str, Tuple[float, str, str, str]] = {}

    while True:
        chunk = cur.fetchmany(chunk_size)
        if not chunk:
            break
        scanned_faces += len(chunk)

        embs = np.vstack([np.frombuffer(bytes(row[4]), dtype=np.float32) for row in chunk])
        sims_matrix = embs @ target_mat.T
        row_max = np.max(sims_matrix, axis=1)

        for idx in np.where(row_max >= review_threshold)[0]:
            row = chunk[int(idx)]
            pid = row[0]
            score = float(row_max[int(idx)])
            prev = best_by_photo.get(pid)
            if prev is None or score > prev[0]:
                best_by_photo[pid] = (score, row[1] or "", row[2] or "", row[3])

    file_names: Dict[str, str] = {}
    if best_by_photo:
        matched_ids = list(best_by_photo.keys())
        for i in range(0, len(matched_ids), 500):
            chunk_ids = matched_ids[i : i + 500]
            if use_pg:
                cur.execute(
                    "SELECT file_id, file_name FROM indexed_photos WHERE event_id = %s AND file_id = ANY(%s)",
                    (event_id, chunk_ids),
                )
            else:
                placeholders = ",".join("?" for _ in chunk_ids)
                cur.execute(
                    f"SELECT file_id, file_name FROM indexed_photos WHERE event_id = ? AND file_id IN ({placeholders})",
                    [event_id, *chunk_ids],
                )
            for fid, fname in cur.fetchall():
                file_names[fid] = fname or fid

    conn.close()

    high_matches = []
    review_matches = []
    for pid, (score, aid, aname, purl) in best_by_photo.items():
        item = {
            "photo_id": pid,
            "file_name": file_names.get(pid, pid),
            "album_id": aid,
            "album_name": aname,
            "photo_url": purl,
            "similarity": round(score, 4),
            "match_percentage": int(round(score * 100)),
        }
        if score >= threshold:
            item["tier"] = "high"
            high_matches.append(item)
        else:
            item["tier"] = "review"
            review_matches.append(item)

    high_matches.sort(key=lambda x: x["similarity"], reverse=True)
    review_matches.sort(key=lambda x: x["similarity"], reverse=True)

    return {
        "scanned_faces": scanned_faces,
        "high_confidence": high_matches,
        "review": review_matches,
    }


def get_faces_for_export(db_path: str, event_id: str) -> List[Tuple[str, str, str, str, int, str, bytes, str]]:
    conn, use_pg = _read_target(db_path)
    cur = conn.cursor()
    p = "%s" if use_pg else "?"
    cur.execute(
        f"""
        SELECT f.photo_id, f.album_id, f.album_name, f.photo_url, f.face_index, f.bbox, f.embedding,
               COALESCE(p.file_name, f.photo_id)
        FROM face_embeddings f
        LEFT JOIN indexed_photos p ON f.event_id = p.event_id AND f.photo_id = p.file_id
        WHERE f.event_id = {p}
        """,
        (event_id,),
    )
    rows = cur.fetchall()
    conn.close()
    return [(r[0], r[1] or "", r[2] or "", r[3], r[4], r[5] or "[]", bytes(r[6]), r[7] or r[0]) for r in rows]


def list_events_summary(db_path: str) -> List[Dict[str, Any]]:
    conn, _ = _read_target(db_path)
    cur = conn.cursor()
    cur.execute(
        """
        SELECT e.event_id, e.event_name, e.status, e.total_files, e.processed_files, e.message, e.updated_at,
               (SELECT COUNT(DISTINCT photo_id) FROM face_embeddings f WHERE f.event_id = e.event_id) as photos_with_faces,
               (SELECT COUNT(*) FROM face_embeddings f WHERE f.event_id = e.event_id) as total_faces
        FROM events e
        ORDER BY e.updated_at DESC
        """
    )
    events_map: Dict[str, Dict[str, Any]] = {}
    for eid, ename, st, total_f, proc_f, msg, upd, p_faces, t_faces in cur.fetchall():
        events_map[eid] = {
            "event_id": eid,
            "event_name": ename,
            "status": st,
            "total_files": total_f or p_faces or 0,
            "processed_files": proc_f or p_faces or 0,
            "photos_indexed": p_faces or 0,
            "faces_indexed": t_faces or 0,
            "message": msg or "",
            "updated_at": str(upd) if upd is not None else None,
        }

    cur.execute("SELECT event_id, COUNT(DISTINCT photo_id), COUNT(*) FROM face_embeddings GROUP BY event_id")
    for eid, p_cnt, f_cnt in cur.fetchall():
        if eid not in events_map:
            events_map[eid] = {
                "event_id": eid,
                "event_name": eid,
                "status": "ready",
                "total_files": p_cnt,
                "processed_files": p_cnt,
                "photos_indexed": p_cnt,
                "faces_indexed": f_cnt,
                "message": "",
                "updated_at": None,
            }
    conn.close()
    return list(events_map.values())


def get_event_stats_summary(db_path: str, event_id: str) -> Dict[str, Any]:
    conn, use_pg = _read_target(db_path)
    cur = conn.cursor()
    p = "%s" if use_pg else "?"
    cur.execute(
        f"SELECT COUNT(DISTINCT photo_id), COUNT(*) FROM face_embeddings WHERE event_id = {p}",
        (event_id,),
    )
    photos, faces = cur.fetchone()
    cur.execute(f"SELECT COUNT(*) FROM indexed_photos WHERE event_id = {p}", (event_id,))
    total_indexed = cur.fetchone()[0]
    conn.close()
    return {
        "event_id": event_id,
        "photos_indexed": photos or 0,
        "faces_indexed": faces or 0,
        "total_scanned_files": total_indexed or photos or 0,
    }


def get_event_status_row(db_path: str, event_id: str) -> Optional[Tuple[Any, ...]]:
    conn, use_pg = _read_target(db_path)
    cur = conn.cursor()
    p = "%s" if use_pg else "?"
    cur.execute(
        f"SELECT event_name, status, total_files, processed_files, faces_found, message, updated_at FROM events WHERE event_id = {p}",
        (event_id,),
    )
    row = cur.fetchone()
    conn.close()
    return row


def delete_event_data(db_path: str, event_id: str) -> int:
    deleted = 0
    for use_pg in _write_targets():
        conn = _connect(db_path, use_pg)
        cur = conn.cursor()
        p = "%s" if use_pg else "?"
        cur.execute(f"DELETE FROM face_embeddings WHERE event_id = {p}", (event_id,))
        if use_pg or not is_postgres():
            deleted = cur.rowcount
        cur.execute(f"DELETE FROM indexed_photos WHERE event_id = {p}", (event_id,))
        cur.execute(f"DELETE FROM events WHERE event_id = {p}", (event_id,))
        conn.commit()
        conn.close()
    return deleted


def get_indexed_photos_for_export(db_path: str, event_id: str) -> List[Tuple[str, str, str, str, int]]:
    conn, use_pg = _read_target(db_path)
    cur = conn.cursor()
    p = "%s" if use_pg else "?"
    cur.execute(
        f"""
        SELECT file_id, file_name, folder_id, folder_name, face_count
        FROM indexed_photos
        WHERE event_id = {p}
        ORDER BY folder_name, file_name
        """,
        (event_id,),
    )
    rows = cur.fetchall()
    conn.close()
    return [(r[0], r[1] or r[0], r[2] or "", r[3] or "", r[4] or 0) for r in rows]


def save_indexed_photos_metadata(
    db_path: str,
    event_id: str,
    event_name: str,
    photos: List[Dict[str, Any]],
) -> int:
    if not photos:
        return 0
    rows = [
        (
            event_id,
            it["file_id"],
            it.get("file_name") or it["file_id"],
            it.get("folder_id") or "",
            it.get("folder_name") or "",
            int(it.get("face_count") or 0),
        )
        for it in photos
    ]

    for use_pg in _write_targets():
        conn = _connect(db_path, use_pg)
        cur = conn.cursor()
        p = "%s" if use_pg else "?"

        cur.execute(
            f"""
            INSERT INTO events (event_id, event_name, status, message, updated_at)
            VALUES ({p}, {p}, 'completed', 'Synced photos metadata', CURRENT_TIMESTAMP)
            ON CONFLICT (event_id) DO UPDATE SET
                event_name = EXCLUDED.event_name,
                updated_at = CURRENT_TIMESTAMP
            """,
            (event_id, event_name or event_id),
        )

        if use_pg and execute_values is not None:
            execute_values(
                cur,
                """
                INSERT INTO indexed_photos
                (event_id, file_id, file_name, folder_id, folder_name, face_count)
                VALUES %s
                ON CONFLICT (event_id, file_id) DO UPDATE SET
                    file_name = EXCLUDED.file_name,
                    folder_id = EXCLUDED.folder_id,
                    folder_name = EXCLUDED.folder_name,
                    face_count = EXCLUDED.face_count
                """,
                rows,
            )
        else:
            cur.executemany(
                f"""
                INSERT INTO indexed_photos
                (event_id, file_id, file_name, folder_id, folder_name, face_count)
                VALUES ({p}, {p}, {p}, {p}, {p}, {p})
                ON CONFLICT (event_id, file_id) DO UPDATE SET
                    file_name = EXCLUDED.file_name,
                    folder_id = EXCLUDED.folder_id,
                    folder_name = EXCLUDED.folder_name,
                    face_count = EXCLUDED.face_count
                """,
                rows,
            )

        conn.commit()
        conn.close()
    return len(rows)


def get_event_all_photos(
    db_path: str,
    event_id: str,
    album_name: str = "ALL",
    offset: int = 0,
    limit: int = 60,
) -> Dict[str, Any]:
    conn, use_pg = _read_target(db_path)
    cur = conn.cursor()
    p = "%s" if use_pg else "?"

    cur.execute(
        f"SELECT DISTINCT folder_name FROM indexed_photos WHERE event_id = {p} AND folder_name != '' ORDER BY folder_name",
        (event_id,),
    )
    albums = [r[0] for r in cur.fetchall()]

    if album_name and album_name != "ALL":
        cur.execute(
            f"SELECT COUNT(*) FROM indexed_photos WHERE event_id = {p} AND folder_name = {p}",
            (event_id, album_name),
        )
        total = cur.fetchone()[0]
        cur.execute(
            f"""
            SELECT file_id, file_name, folder_id, folder_name, face_count
            FROM indexed_photos
            WHERE event_id = {p} AND folder_name = {p}
            ORDER BY folder_name, file_name
            LIMIT {p} OFFSET {p}
            """,
            (event_id, album_name, limit, offset),
        )
    else:
        cur.execute(f"SELECT COUNT(*) FROM indexed_photos WHERE event_id = {p}", (event_id,))
        total = cur.fetchone()[0]
        cur.execute(
            f"""
            SELECT file_id, file_name, folder_id, folder_name, face_count
            FROM indexed_photos
            WHERE event_id = {p}
            ORDER BY folder_name, file_name
            LIMIT {p} OFFSET {p}
            """,
            (event_id, limit, offset),
        )

    rows = cur.fetchall()
    conn.close()
    photos = [
        {
            "photo_id": r[0],
            "file_name": r[1] or r[0],
            "album_id": r[2] or "",
            "album_name": r[3] or "Wedding",
            "face_count": r[4] or 0,
        }
        for r in rows
    ]
    return {"photos": photos, "total": total, "albums": albums}
