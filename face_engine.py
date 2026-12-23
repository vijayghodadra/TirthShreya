import io
import os
from typing import List, Dict, Any, Optional, Union
import numpy as np
from PIL import Image, ImageOps
import cv2
import insightface
from insightface.app import FaceAnalysis

class FaceRecognitionEngine:
    """
    Production-grade Deep Metric Face Recognition Engine powered by InsightFace buffalo_l.
    - SCRFD for high-accuracy face detection (handles group photos, side poses, lighting variance)
    - 5-point facial landmark alignment
    - ResNet50 ArcFace deep embedding extraction (512-dimensional, L2-normalized)
    - Multi-angle selfie matching (Front, Left, Right) with vectorized Cosine Similarity
    """
    def __init__(self, model_name: str = "buffalo_sc", ctx_id: int = 0, det_size: tuple = (640, 640)):
        self.model_name = model_name
        self.embedding_dim = 512
        print(f"Loading InsightFace engine with model '{model_name}' (optimized for 512MB RAM)...")
        self.app = FaceAnalysis(name=model_name, providers=['CPUExecutionProvider'])
        self.app.prepare(ctx_id=ctx_id, det_size=det_size)
        print(f"InsightFace engine '{model_name}' ready (512-dim ArcFace embeddings, SCRFD detector)!")

    def load_image(self, image_source: Union[bytes, str]) -> np.ndarray:
        """
        Loads an image from raw bytes or file path.
        Applies EXIF auto-rotation (fixes inverted/rotated mobile photos).
        Returns BGR numpy image for OpenCV/InsightFace.
        """
        if isinstance(image_source, str):
            if not os.path.exists(image_source):
                raise FileNotFoundError(f"Image not found at path: {image_source}")
            pil_img = Image.open(image_source)
        else:
            pil_img = Image.open(io.BytesIO(image_source))

        # Fix orientation according to EXIF metadata (essential for phone cameras)
        pil_img = ImageOps.exif_transpose(pil_img)

        if pil_img.mode != "RGB":
            pil_img = pil_img.convert("RGB")

        rgb_np = np.array(pil_img)
        bgr_np = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2BGR)
        return bgr_np

    @staticmethod
    def bbox_iou(box_a: List[int], box_b: List[int]) -> float:
        x1 = max(box_a[0], box_b[0])
        y1 = max(box_a[1], box_b[1])
        x2 = min(box_a[2], box_b[2])
        y2 = min(box_a[3], box_b[3])
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        if inter == 0:
            return 0.0
        area_a = max(1, (box_a[2] - box_a[0]) * (box_a[3] - box_a[1]))
        area_b = max(1, (box_b[2] - box_b[0]) * (box_b[3] - box_b[1]))
        return inter / float(area_a + area_b - inter)

    def detect_and_embed(
        self,
        image_source: Union[bytes, str],
        min_face_size: int = 24,
        min_det_score: float = 0.35
    ) -> Dict[str, Any]:
        """
        Detects all faces in an image and extracts 512-d normalized ArcFace embeddings.
        """
        img_bgr = self.load_image(image_source)
        faces = self.app.get(img_bgr)

        results = []
        for f in faces:
            bbox = f.bbox.astype(int).tolist()
            w = bbox[2] - bbox[0]
            h = bbox[3] - bbox[1]

            if f.det_score < min_det_score or min(w, h) < min_face_size:
                continue

            # Ensure embedding is L2-normalized float32
            emb = f.normed_embedding.astype(np.float32)
            results.append({
                "bbox": bbox,
                "confidence": float(f.det_score),
                "embedding": emb.tolist(),
            })

        best_emb = results[0]["embedding"] if results else []
        best_conf = results[0]["confidence"] if results else 0.0

        return {
            "face_detected": len(results) > 0,
            "face_count": len(results),
            "confidence": best_conf,
            "embedding": best_emb,
            "faces": results,
        }

    def compute_cosine_similarity(self, emb1: List[float], emb2: List[float]) -> float:
        """
        Computes cosine similarity between two 512-d normalized vectors:
        Cosine Similarity = dot(A, B) since ||A|| == ||B|| == 1.
        """
        vec1 = np.array(emb1, dtype=np.float32)
        vec2 = np.array(emb2, dtype=np.float32)
        n1 = np.linalg.norm(vec1)
        n2 = np.linalg.norm(vec2)
        if n1 == 0 or n2 == 0:
            return 0.0
        return float(np.dot(vec1, vec2) / (n1 * n2))

    def match_faces_in_group(
        self,
        target_embeddings: List[List[float]],
        group_photos_embeddings: List[Dict[str, Any]],
        threshold: float = 0.45,
        review_threshold: float = 0.38,
    ) -> Dict[str, Any]:
        """
        Matches 1 or more target selfie embeddings against all photos in an event.
        - Supports multi-selfie matching (max similarity across front/left/right selfies)
        - Classifies into 'high' (Your Photos) and 'review' (Maybe You)
        """
        if not target_embeddings or not group_photos_embeddings:
            return {"high_confidence": [], "review": []}

        target_mat = np.array(target_embeddings, dtype=np.float32)  # (S, 512)

        high_matches = []
        review_matches = []

        for photo in group_photos_embeddings:
            photo_id = photo.get("photo_id")
            faces = photo.get("faces", [])
            if not faces:
                continue

            photo_face_embs = [f.get("embedding") for f in faces if f.get("embedding")]
            if not photo_face_embs:
                continue

            event_mat = np.array(photo_face_embs, dtype=np.float32)  # (F, 512)
            # Matrix dot product: (F, S)
            sim_matrix = event_mat @ target_mat.T
            max_sim = float(np.max(sim_matrix))

            match_data = {
                "photo_id": photo_id,
                "album_id": photo.get("album_id", ""),
                "album_name": photo.get("album_name", ""),
                "photo_url": photo.get("url", photo.get("photo_url", "")),
                "similarity": round(max_sim, 4),
                "match_percentage": int(round(max_sim * 100)),
            }

            if max_sim >= threshold:
                match_data["tier"] = "high"
                high_matches.append(match_data)
            elif max_sim >= review_threshold:
                match_data["tier"] = "review"
                review_matches.append(match_data)

        high_matches.sort(key=lambda x: x["similarity"], reverse=True)
        review_matches.sort(key=lambda x: x["similarity"], reverse=True)

        return {
            "high_confidence": high_matches,
            "review": review_matches,
        }
