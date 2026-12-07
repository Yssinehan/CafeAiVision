"""CaféVision Dataset Studio — CPU-only, local video/image annotation tools.

This module is independent of YOLO, RF-DETR, and the existing CaféVision app.
It NEVER constructs annotations from model predictions.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import re
import shutil
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
from PIL import Image, ImageOps

CLASSES = ("cup", "bottle", "glass")
SOURCE_ORIGINS = ("authorized_real", "synthetic_test", "demonstration", "unverified")
SCHEMA_VERSION = "1.1"
DEFAULT_WORKSPACE = Path(__file__).resolve().parents[1] / "dataset_studio_nouveau"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    try:
        with temp.open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2, sort_keys=True)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def load_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        obj = json.load(f)
    if not isinstance(obj, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return obj


def video_digest(path: Path) -> str:
    """Hash full file, so renamed copies share the same group and cannot leak between splits."""
    hash_ = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hash_.update(chunk)
    return hash_.hexdigest()


def safe_id(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", name).strip("_")[:48]
    return slug or "video"


def video_metadata(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f"Impossible d'ouvrir la vidéo : {path.name}")
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if not math.isfinite(fps) or fps <= 0 or width <= 0 or height <= 0:
            raise ValueError("Vidéo non exploitable (FPS/dimensions invalides)")
        return {
            "fps": fps, "total_frames": frames, "width": width,
            "height": height, "duration_s": frames / fps if frames > 0 else None,
        }
    finally:
        cap.release()


def sampled_indices(total_frames: int, fps: float, every_seconds: float, max_frames: int) -> list[int]:
    if not math.isfinite(fps) or fps <= 0 or not math.isfinite(every_seconds) or every_seconds <= 0:
        raise ValueError("fps et intervalle doivent être > 0")
    if max_frames < 1 or total_frames < 1:
        raise ValueError("Nombre d'images invalide")
    # Deterministic sampling without duplicate indices at high sampling rates.
    step = max(1, round(fps * every_seconds))
    return list(range(0, total_frames, step))[:max_frames]


def frame_quality(frame_bgr) -> dict:
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    light = float(gray.mean())
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    alerts = []
    if light < 45: alerts.append("sombre")
    if light > 215: alerts.append("surexposée")
    if sharpness < 50: alerts.append("floue_possible")
    return {"luminosity": round(light, 1), "laplacian_var": round(sharpness, 1), "warnings": alerts}


def perceptual_hash(frame_bgr) -> str:
    """Return a dependency-free 64-bit DCT hash for conservative duplicate warnings."""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if frame_bgr.ndim == 3 else frame_bgr
    resized = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype("float32")
    low_frequency = cv2.dct(resized)[:8, :8].flatten()
    median = float(sorted(low_frequency[1:])[len(low_frequency[1:]) // 2])
    value = 0
    for coefficient in low_frequency:
        value = (value << 1) | int(coefficient > median)
    return f"{value:016x}"


def _hash_distance(first: str, second: str) -> int:
    return (int(first, 16) ^ int(second, 16)).bit_count()


def dataset_location(base: Path, video_id: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", video_id):
        raise ValueError("video_id invalide")
    return Path(base) / "videos" / video_id


def scene_is_suitable(meta: dict) -> bool:
    return bool(meta.get("suitable_scene", meta.get("suitable_counter", False)))


def sync_source_registry(base: Path, meta: dict) -> None:
    registry_path = Path(base) / "source_registry.json"
    registry = load_json(registry_path) if registry_path.exists() else {
        "schema_version": SCHEMA_VERSION, "sources": {}
    }
    registry["schema_version"] = SCHEMA_VERSION
    sources = registry.get("sources")
    if not isinstance(sources, dict):
        raise ValueError(f"source_registry.sources invalide : {registry_path}")
    annotations = read_annotations(base, meta["video_id"])
    sources[meta["video_id"]] = _source_record(meta, annotations)
    atomic_json(registry_path, registry)


def ingest_video(video: Path, base: Path, *, every_seconds: float = 1.0,
                 max_frames: int = 120, source_allowed: bool = False,
                 suitable_scene: bool = False, source_origin: str = "unverified",
                 usage_rights: str = "", recording_session_id: str = "") -> dict:
    """Extract selected JPG frames, deduplicate by SHA256, preserve existing human labels.

    Caller must confirm authorized use explicitly; local only, no remote uploads.
    """
    video = Path(video)
    base = Path(base)
    if not source_allowed:
        raise PermissionError("Confirmer les droits d'utilisation de la vidéo avant import")
    if source_origin not in SOURCE_ORIGINS:
        raise ValueError(f"Origine de vidéo inconnue : {source_origin}")
    info = video_metadata(video)
    if info["total_frames"] < 1:
        raise ValueError("Nombre d'images inconnu : vidéo incompatible avec l'échantillonnage")
    digest = video_digest(video)
    video_id = f"{safe_id(video.stem)}_{digest[:12]}"
    video_dir = dataset_location(base, video_id)
    video_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = video_dir / "frames"
    frames_dir.mkdir(exist_ok=True)
    metadata_path = video_dir / "metadata.json"
    if metadata_path.exists():
        existing = load_json(metadata_path)
        if existing.get("sha256") != digest:
            raise ValueError("Identifiant vidéo en conflit")
        frames = {int(f["frame_index"]): f for f in existing.get("frames", [])}
        suitable_scene = bool(scene_is_suitable(existing) or suitable_scene)
        if source_origin == "unverified":
            source_origin = existing.get("source_origin", source_origin)
        if not usage_rights.strip():
            usage_rights = existing.get("usage_rights", usage_rights)
        if not recording_session_id.strip():
            recording_session_id = existing.get("recording_session_id", recording_session_id)
        imported_at = existing.get("created_at", utc_now())
    else:
        frames = {}
        imported_at = utc_now()
    indices = sampled_indices(info["total_frames"], info["fps"], every_seconds, max_frames)
    capture = cv2.VideoCapture(str(video))
    try:
        if not capture.isOpened():
            raise ValueError("Vidéo illisible")
        for idx in indices:
            if idx in frames and (frames_dir / frames[idx]["file"]).exists():
                continue
            capture.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = capture.read()
            if not ok or frame is None:
                continue
            file_name = f"frame_{idx:08d}.jpg"
            if not cv2.imwrite(str(frames_dir / file_name), frame, [cv2.IMWRITE_JPEG_QUALITY, 90]):
                raise IOError(f"Écriture impossible: {file_name}")
            h, w = frame.shape[:2]
            frames[idx] = {
                "frame_index": idx, "time_s": round(idx / info["fps"], 4),
                "file": file_name, "width": w, "height": h,
                "quality": frame_quality(frame),
                "perceptual_hash": perceptual_hash(frame),
                "color_mean": [round(float(channel), 2) for channel in cv2.mean(frame)[:3]],
            }
    finally:
        capture.release()
    meta = {
        "schema_version": SCHEMA_VERSION, "source_filename": video.name,
        "sha256": digest, "video_id": video_id, "created_at": imported_at,
        "source_authorized": True, "suitable_scene": suitable_scene,
        "source_origin": source_origin, "usage_rights": usage_rights.strip(),
        "recording_session_id": recording_session_id.strip(),
        "purpose": "object_detection_bounding_boxes_only",
        "info": info, "frames": [frames[k] for k in sorted(frames)],
    }
    atomic_json(metadata_path, meta)
    annotation_path = video_dir / "annotations.json"
    if not annotation_path.exists():
        atomic_json(annotation_path, {"schema_version": SCHEMA_VERSION, "frames": {}})
    sync_source_registry(base, meta)
    return meta


def ingest_image(image_path: Path, base: Path, *, source_allowed: bool = False,
                 suitable_scene: bool = False, source_origin: str = "unverified",
                 usage_rights: str = "", recording_session_id: str = "") -> dict:
    """Store one authorized still image as a single-frame dataset source."""
    image_path = Path(image_path)
    base = Path(base)
    if not source_allowed:
        raise PermissionError("Confirmer les droits d'utilisation de l'image avant import")
    if source_origin not in SOURCE_ORIGINS:
        raise ValueError(f"Origine de source inconnue : {source_origin}")
    if not image_path.is_file():
        raise FileNotFoundError(image_path)

    with Image.open(image_path) as source:
        normalized = ImageOps.exif_transpose(source).convert("RGB")
    digest = video_digest(image_path)
    video_id = f"{safe_id(image_path.stem)}_{digest[:12]}"
    source_dir = dataset_location(base, video_id)
    frames_dir = source_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = source_dir / "metadata.json"
    if metadata_path.exists():
        existing = load_json(metadata_path)
        if existing.get("sha256") != digest:
            raise ValueError("Identifiant image en conflit")
        if "suitable_scene" not in existing:
            existing["suitable_scene"] = scene_is_suitable(existing)
            existing.pop("suitable_counter", None)
            existing["schema_version"] = SCHEMA_VERSION
            atomic_json(metadata_path, existing)
        sync_source_registry(base, existing)
        return existing

    frame_name = "frame_00000000.jpg"
    frame_path = frames_dir / frame_name
    normalized.save(frame_path, format="JPEG", quality=90)

    frame = cv2.imread(str(frame_path))
    if frame is None:
        raise IOError(f"Image importée illisible : {image_path.name}")
    height, width = frame.shape[:2]
    info = {"fps": 1.0, "total_frames": 1, "width": width, "height": height,
            "duration_s": 0.0}
    meta = {
        "schema_version": SCHEMA_VERSION, "source_filename": image_path.name,
        "sha256": digest, "video_id": video_id, "created_at": utc_now(),
        "source_authorized": True, "suitable_scene": suitable_scene,
        "source_origin": source_origin, "usage_rights": usage_rights.strip(),
        "recording_session_id": recording_session_id.strip(),
        "purpose": "object_detection_bounding_boxes_only",
        "info": info,
        "frames": [{
            "frame_index": 0, "time_s": 0.0, "file": frame_name,
            "width": width, "height": height, "quality": frame_quality(frame),
            "perceptual_hash": perceptual_hash(frame),
            "color_mean": [round(float(channel), 2) for channel in cv2.mean(frame)[:3]],
        }],
    }
    atomic_json(metadata_path, meta)
    atomic_json(source_dir / "annotations.json", {"schema_version": SCHEMA_VERSION, "frames": {}})
    sync_source_registry(base, meta)
    return meta


def list_videos(base: Path) -> list[dict]:
    records = []
    root = Path(base) / "videos"
    if not root.is_dir():
        return records
    for path in sorted(root.iterdir()):
        if path.is_dir() and (path / "metadata.json").is_file():
            try:
                records.append(load_json(path / "metadata.json"))
            except (ValueError, OSError, json.JSONDecodeError):
                continue
    return records


def _source_record(meta: dict, annotations: dict | None = None) -> dict:
    frames = (annotations or {}).get("frames", {})
    categories = sorted({
        box.get("class_name")
        for item in frames.values()
        for box in item.get("boxes", [])
        if isinstance(box, dict) and isinstance(box.get("class_name"), str)
    })
    return {
        "video_id": meta["video_id"],
        "filename": meta["source_filename"],
        "sha256": meta["sha256"],
        "imported_at": meta["created_at"],
        "resolution": [meta["info"]["width"], meta["info"]["height"]],
        "duration_s": meta["info"]["duration_s"],
        "extracted_frames": len(meta["frames"]),
        "annotated_frames": sum(bool(item.get("reviewed")) for item in frames.values()),
        "categories": categories,
        "origin": meta.get("source_origin", "unverified"),
        "usage_rights": meta.get("usage_rights", ""),
        "source_authorized": bool(meta.get("source_authorized")),
        "recording_session_id": meta.get("recording_session_id", ""),
        "suitable_scene": scene_is_suitable(meta),
    }


def _perceptual_signature_for_frame(
    base: Path, meta: dict, frame: dict
) -> tuple[str, tuple[float, float, float]] | None:
    digest = frame.get("perceptual_hash")
    color_mean = frame.get("color_mean")
    if (isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{16}", digest)
            and isinstance(color_mean, list) and len(color_mean) == 3):
        return digest, tuple(float(channel) for channel in color_mean)
    path = dataset_location(base, meta["video_id"]) / "frames" / frame["file"]
    image = cv2.imread(str(path))
    if image is None:
        return None
    return perceptual_hash(image), tuple(float(channel) for channel in cv2.mean(image)[:3])


def near_duplicate_frame_pairs(videos: list[dict], base: Path, *,
                               threshold: int = 6, max_frames_per_video: int = 24,
                               max_pairs: int = 100) -> list[dict]:
    """Report likely visual duplicates across video sources without deleting anything."""
    if threshold < 0 or max_frames_per_video < 1 or max_pairs < 1:
        raise ValueError("Seuil et limites de détection invalides")
    sampled = {}
    for meta in videos:
        frames = meta.get("frames", [])
        if len(frames) > max_frames_per_video:
            if max_frames_per_video == 1:
                frames = [frames[0]]
            else:
                positions = [round(i * (len(frames) - 1) / (max_frames_per_video - 1))
                             for i in range(max_frames_per_video)]
                frames = [frames[i] for i in sorted(set(positions))]
        signatures = []
        for frame in frames:
            signature = _perceptual_signature_for_frame(base, meta, frame)
            if signature is not None:
                signatures.append((signature[0], signature[1], frame["file"]))
        sampled[meta["video_id"]] = signatures
    pairs = []
    for first_index, first in enumerate(videos):
        for second in videos[first_index + 1:]:
            if first.get("sha256") == second.get("sha256"):
                continue
            best = None
            for first_hash, first_color, first_file in sampled[first["video_id"]]:
                for second_hash, second_color, second_file in sampled[second["video_id"]]:
                    distance = _hash_distance(first_hash, second_hash)
                    color_distance = sum(abs(a - b) for a, b in zip(first_color, second_color)) / 3
                    score = distance + color_distance / 8
                    if (distance <= threshold and color_distance <= 8
                            and (best is None or score < best["score"])):
                        best = {
                            "first_video_id": first["video_id"], "first_frame": first_file,
                            "second_video_id": second["video_id"], "second_frame": second_file,
                            "distance": distance, "mean_color_distance": round(color_distance, 2),
                            "score": score,
                        }
            if best is not None:
                pairs.append({key: value for key, value in best.items() if key != "score"})
                if len(pairs) >= max_pairs:
                    return pairs
    return pairs


def source_group_mapping(videos: list[dict], base: Path) -> tuple[dict[str, str], list[dict]]:
    """Group identical, same-session, and near-duplicate videos for split isolation."""
    parent = {meta["video_id"]: meta["video_id"] for meta in videos}

    def find(video_id: str) -> str:
        while parent[video_id] != video_id:
            parent[video_id] = parent[parent[video_id]]
            video_id = parent[video_id]
        return video_id

    def union(first_id: str, second_id: str) -> None:
        first_root, second_root = find(first_id), find(second_id)
        if first_root != second_root:
            parent[max(first_root, second_root)] = min(first_root, second_root)

    by_digest = {}
    by_session = {}
    for meta in videos:
        by_digest.setdefault(meta["sha256"], []).append(meta["video_id"])
        session_id = str(meta.get("recording_session_id", "")).strip().casefold()
        if session_id:
            by_session.setdefault(session_id, []).append(meta["video_id"])
    for group in (*by_digest.values(), *by_session.values()):
        for video_id in group[1:]:
            union(group[0], video_id)
    near_pairs = near_duplicate_frame_pairs(videos, base)
    for pair in near_pairs:
        union(pair["first_video_id"], pair["second_video_id"])
    members = {}
    for video_id in parent:
        members.setdefault(find(video_id), []).append(video_id)
    mapping = {}
    for group in members.values():
        digests = sorted(
            meta["sha256"] for meta in videos if meta["video_id"] in group
        )
        group_id = "group_" + hashlib.sha256("|".join(digests).encode("ascii")).hexdigest()[:16]
        for video_id in group:
            mapping[video_id] = group_id
    return mapping, near_pairs


def read_annotations(base: Path, video_id: str) -> dict:
    path = dataset_location(base, video_id) / "annotations.json"
    if not path.exists():
        return {"schema_version": SCHEMA_VERSION, "frames": {}}
    data = load_json(path)
    if not isinstance(data.get("frames", {}), dict):
        raise ValueError("annotations.frames invalide")
    return data


def validate_bbox(bbox: list[float], width: int, height: int) -> list[float]:
    if len(bbox) != 4 or not all(isinstance(n, (int, float)) and math.isfinite(n) for n in bbox):
        raise ValueError("bbox doit contenir quatre nombres finis")
    x1, y1, x2, y2 = map(float, bbox)
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError(f"Bounding box hors image ou vide : {bbox}")
    return [round(x1, 3), round(y1, 3), round(x2, 3), round(y2, 3)]


def set_frame_review(base: Path, video_id: str, filename: str, *, reviewed: bool,
                     boxes: list[dict]) -> dict:
    root = dataset_location(base, video_id)
    meta = load_json(root / "metadata.json")
    frame = next((f for f in meta["frames"] if f["file"] == filename), None)
    if frame is None:
        raise ValueError("Image absente du manifeste")
    sanitized = []
    for item in boxes:
        category = str(item["class_name"])
        if category not in CLASSES:
            raise ValueError(f"Classe inconnue : {category}")
        sanitized.append({"class_name": category,
                          "bbox": validate_bbox(item["bbox"], frame["width"], frame["height"])})
    annotations = read_annotations(base, video_id)
    annotations["frames"][filename] = {
        "reviewed": bool(reviewed),
        "boxes": sanitized,
        "updated_at": utc_now(),
        "origin": "human",
    }
    atomic_json(root / "annotations.json", annotations)
    sync_source_registry(base, meta)
    return annotations["frames"][filename]


def reviewed_frames(base: Path, *, include_unsuitable: bool = False) -> list[dict]:
    """Exportable human-reviewed frames, including explicit negative examples."""
    result = []
    for meta in list_videos(base):
        if not meta.get("source_authorized", False):
            continue
        if not include_unsuitable and not scene_is_suitable(meta):
            continue
        vid = meta["video_id"]
        anns = read_annotations(base, vid).get("frames", {})
        for frame in meta["frames"]:
            entry = anns.get(frame["file"])
            if entry is None or not entry.get("reviewed", False) or entry.get("origin") != "human":
                continue
            for box in entry.get("boxes", []):
                if box["class_name"] not in CLASSES:
                    raise ValueError(f"Classe non reconnue : {box}")
                validate_bbox(box["bbox"], frame["width"], frame["height"])
            result.append({"video_id": vid, "source_sha256": meta["sha256"],
                           "frame": frame, "boxes": entry["boxes"],
                           "image_path": dataset_location(base, vid) / "frames" / frame["file"]})
    return result


def dataset_statistics(base: Path) -> dict:
    return dataset_quality_report(base)


def dataset_quality_report(base: Path) -> dict:
    """Audit stored image and annotation records without modifying source data."""
    videos = list_videos(base)
    frames = total_boxes = annotated_frames = negative_frames = unreviewed_frames = reviewed_count = 0
    corrupt_images = invalid_boxes = unknown_categories = duplicate_boxes = 0
    per_class = Counter()
    issues = []
    luminosities = []
    sharpness_values = []
    resolutions = set()
    suitable_sources = 0
    blur_warnings = 0
    low_resolution_frames = 0
    for meta in videos:
        suitable_sources += scene_is_suitable(meta)
        try:
            annotations = read_annotations(base, meta["video_id"]).get("frames", {})
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            annotations = {}
            issues.append({"type": "invalid_annotation_manifest", "video_id": meta["video_id"],
                           "message": str(exc)})
        for frame in meta.get("frames", []):
            frames += 1
            filename = frame["file"]
            resolutions.add((frame.get("width"), frame.get("height")))
            if frame.get("width", 0) < 320 or frame.get("height", 0) < 240:
                low_resolution_frames += 1
            quality = frame.get("quality", {})
            if not isinstance(quality, dict):
                quality = {}
            if isinstance(quality.get("luminosity"), (int, float)):
                luminosities.append(float(quality["luminosity"]))
            if isinstance(quality.get("laplacian_var"), (int, float)):
                sharpness_values.append(float(quality["laplacian_var"]))
            blur_warnings += "floue_possible" in quality.get("warnings", [])
            image_path = dataset_location(base, meta["video_id"]) / "frames" / filename
            decoded = cv2.imread(str(image_path)) if image_path.is_file() else None
            if decoded is None:
                corrupt_images += 1
                issues.append({"type": "missing_or_corrupt_image", "video_id": meta["video_id"],
                               "frame": filename})
            item = annotations.get(filename)
            if not isinstance(item, dict) or not item.get("reviewed", False):
                unreviewed_frames += 1
                continue
            reviewed_count += 1
            boxes = item.get("boxes", [])
            if not isinstance(boxes, list):
                invalid_boxes += 1
                issues.append({"type": "invalid_annotation_list", "video_id": meta["video_id"],
                               "frame": filename})
                continue
            if not boxes:
                negative_frames += 1
                continue
            annotated_frames += 1
            observed = []
            for box in boxes:
                if not isinstance(box, dict):
                    invalid_boxes += 1
                    issues.append({"type": "invalid_annotation", "video_id": meta["video_id"],
                                   "frame": filename})
                    continue
                category = box.get("class_name")
                if category not in CLASSES:
                    unknown_categories += 1
                    issues.append({"type": "unknown_category", "video_id": meta["video_id"],
                                   "frame": filename, "category": str(category)})
                else:
                    per_class[category] += 1
                try:
                    normalized = tuple(validate_bbox(box["bbox"], frame["width"], frame["height"]))
                except (KeyError, TypeError, ValueError):
                    invalid_boxes += 1
                    issues.append({"type": "invalid_bbox", "video_id": meta["video_id"],
                                   "frame": filename})
                    continue
                identity = (str(category), normalized)
                duplicate = False
                for observed_category, observed_box in observed:
                    if observed_category != identity[0]:
                        continue
                    x1 = max(normalized[0], observed_box[0])
                    y1 = max(normalized[1], observed_box[1])
                    x2 = min(normalized[2], observed_box[2])
                    y2 = min(normalized[3], observed_box[3])
                    intersection = max(0, x2 - x1) * max(0, y2 - y1)
                    union_area = (
                        (normalized[2] - normalized[0]) * (normalized[3] - normalized[1])
                        + (observed_box[2] - observed_box[0]) * (observed_box[3] - observed_box[1])
                        - intersection
                    )
                    if union_area and intersection / union_area >= .98:
                        duplicate = True
                        break
                if duplicate:
                    duplicate_boxes += 1
                    issues.append({"type": "duplicate_annotation", "video_id": meta["video_id"],
                                   "frame": filename, "category": category})
                observed.append(identity)
                total_boxes += 1
    groups, near_duplicates = source_group_mapping(videos, base)
    origins = Counter(v.get("source_origin", "unverified") for v in videos)
    missing_classes = sorted(set(CLASSES) - set(per_class))
    warnings = []
    if annotated_frames < 200:
        warnings.append(
            f"{annotated_frames} image(s) annotée(s) sur l'objectif de collecte de 200–300; "
            "ne pas compléter avec des images synthétiques."
        )
    if unreviewed_frames:
        warnings.append(f"{unreviewed_frames} image(s) ne sont pas encore vérifiées.")
    if missing_classes:
        warnings.append("Classe(s) sans annotation : " + ", ".join(missing_classes))
    if near_duplicates:
        warnings.append(f"{len(near_duplicates)} paire(s) de vidéos probablement similaires; vérifie la provenance.")
    if any(v.get("source_origin", "unverified") != "authorized_real" for v in videos):
        warnings.append("Des sources ne sont pas confirmées comme réelles et autorisées; dataset non éligible à une validation produit.")
    if len(set(groups.values())) < 3:
        warnings.append("Moins de trois groupes de tournage indépendants : split train/val/test indisponible.")
    if 3 <= len(set(groups.values())) < 10:
        warnings.append("Moins de 10 groupes indépendants : les proportions 70/20/10 et la représentativité restent fragiles.")
    total_class_boxes = sum(per_class.values())
    if total_class_boxes and max(per_class.values()) / total_class_boxes > .75:
        dominant = max(per_class, key=per_class.get)
        warnings.append(f"Classe dominante ({dominant}) : plus de 75 % des boîtes.")
    if len(luminosities) > 1 and max(luminosities) - min(luminosities) < 20:
        warnings.append("La luminosité des images varie peu; vérifie la diversité des conditions d'éclairage.")
    if low_resolution_frames:
        warnings.append(
            f"{low_resolution_frames} image(s) sous 320×240; vérifie si les contenants restent assez visibles."
        )
    return {
        "videos": len(videos), "suitable_sources": suitable_sources,
        "source_groups": len(set(groups.values())),
        "source_video_groups": len(set(groups.values())),
        "recording_sessions": len({v.get("recording_session_id", "").casefold()
                                   for v in videos if v.get("recording_session_id", "").strip()}),
        "extracted_frames": frames, "reviewed_frames": reviewed_count,
        "annotated_frames": annotated_frames,
        "negative_frames": negative_frames, "unverified_frames": unreviewed_frames,
        "unreviewed_frames": unreviewed_frames,
        "reviewed_empty": negative_frames,
        "bounding_boxes": total_boxes, "per_class": dict(per_class),
        "source_origins": dict(origins), "corrupt_or_missing_images": corrupt_images,
        "blur_warnings": blur_warnings, "low_resolution_frames": low_resolution_frames,
        "resolutions": [list(resolution) for resolution in sorted(resolutions)],
        "brightness_range": [min(luminosities), max(luminosities)] if luminosities else None,
        "sharpness_range": [min(sharpness_values), max(sharpness_values)] if sharpness_values else None,
        "invalid_boxes": invalid_boxes, "unknown_categories": unknown_categories,
        "duplicate_annotations": duplicate_boxes, "near_duplicate_video_pairs": near_duplicates,
        "issues": issues, "warnings": warnings,
        "source_rights_verified": bool(videos) and all(
            v.get("source_origin") == "authorized_real" and v.get("source_authorized")
            and bool(v.get("usage_rights", "").strip()) for v in videos
        ),
        # Readiness for an initial model benchmark requires substantially more than rights.
        "production_eligible": bool(videos) and annotated_frames >= 200
        and len(set(groups.values())) >= 3
        and not (corrupt_images or invalid_boxes or unknown_categories or duplicate_boxes)
        and unreviewed_frames == 0 and not missing_classes
        and all(v.get("source_origin") == "authorized_real"
                and v.get("source_authorized")
                and scene_is_suitable(v)
                and bool(v.get("usage_rights", "").strip()) for v in videos),
    }


def group_video_splits(video_groups: list[str], seed: int = 42) -> dict[str, str]:
    """Assign exact videos (not frames) to train/val/test, requires >= 3 distinct videos.

    Refuse insufficient input rather than fabricate validation independence.
    """
    unique = sorted(set(video_groups))
    if len(unique) < 3:
        raise ValueError("Au moins 3 vidéos sources distinctes sont nécessaires pour train/val/test sans fuite vidéo")
    random.Random(seed).shuffle(unique)
    # Keep whole groups intact; small collections cannot exactly meet 70/20/10.
    n = len(unique)
    n_val = max(1, round(n * .20))
    n_test = max(1, round(n * .10))
    if n_val + n_test >= n:
        n_val, n_test = 1, 1
    mapping = {}
    for i, vid in enumerate(unique):
        mapping[vid] = "val" if i < n_val else ("test" if i < n_val + n_test else "train")
    return mapping


def to_yolo(box: list[float], width: int, height: int, class_name: str) -> str:
    x1, y1, x2, y2 = validate_bbox(box, width, height)
    cls = CLASSES.index(class_name)
    xc, yc = (x1 + x2) / (2 * width), (y1 + y2) / (2 * height)
    bw, bh = (x2 - x1) / width, (y2 - y1) / height
    return f"{cls} {xc:.8f} {yc:.8f} {bw:.8f} {bh:.8f}"


def _coco_structure() -> dict[str, Any]:
    return {"info": {"description": "CaféVision human-annotated frames", "version": SCHEMA_VERSION},
            "licenses": [],
            "images": [], "annotations": [],
            "categories": [{"id": i + 1, "name": v, "supercategory": "container"}
                           for i, v in enumerate(CLASSES)]}


def export_dataset(base: Path, destination: Path, *, seed: int = 42,
                   include_unsuitable: bool = False) -> dict:
    """Write YOLO and COCO exports after full human-reviewed frame validation.

    Refuse group leakage, invalid labels, or an export within the annotation source.
    """
    base, destination = Path(base).resolve(), Path(destination).resolve()
    if destination == base or base in destination.parents:
        # keep source untouched; separate output root avoids ambiguous datasets
        raise ValueError("Destination d'export doit être extérieure au dossier de travail")
    samples = reviewed_frames(base, include_unsuitable=include_unsuitable)
    if not samples:
        raise ValueError("Aucune image revue manuellement et éligible à exporter")
    # Group by full-source content digest: renaming a video doesn't bypass split grouping.
    videos = list_videos(base)
    metadata_by_id = {meta["video_id"]: meta for meta in videos}
    unsupported = sorted({
        sample["video_id"] for sample in samples
        if metadata_by_id[sample["video_id"]].get("source_origin", "unverified")
        not in {"authorized_real", "synthetic_test"}
    })
    if unsupported:
        raise ValueError(
            "Sources non vérifiées exclues de l'export : "
            + ", ".join(unsupported)
            + ". Confirmer leur origine et leurs droits avant export."
        )
    missing_rights = sorted({
        sample["video_id"] for sample in samples
        if metadata_by_id[sample["video_id"]].get("source_origin") == "authorized_real"
        and not metadata_by_id[sample["video_id"]].get("usage_rights", "").strip()
    })
    if missing_rights:
        raise ValueError(
            "Conditions d'utilisation absentes pour : " + ", ".join(missing_rights)
        )
    source_groups, near_duplicates = source_group_mapping(videos, base)
    source_to_group = {
        meta["sha256"]: source_groups[meta["video_id"]] for meta in videos
    }
    split_by_group = group_video_splits(
        [source_to_group[sample["source_sha256"]] for sample in samples], seed=seed
    )
    groups = {
        digest: split_by_group[group_id] for digest, group_id in source_to_group.items()
        if group_id in split_by_group
    }
    # Each split must contain at least one labeled object, not just empty (negative) frames.
    # This is a minimum sanity check, NOT a claim of statistical representativeness.
    positive_per_split = Counter()
    for sample in samples:
        positive_per_split[groups[sample["source_sha256"]]] += len(sample["boxes"])
    missing_positive = [name for name in ("train", "val", "test") if not positive_per_split[name]]
    if missing_positive:
        raise ValueError("Aucun objet annoté dans split(s) " + ", ".join(missing_positive)
                         + " : ajouter des vidéos et annotations variées")
    # Validate all input images and labels *before* creating any export folder.
    # A missing or corrupt JPEG must not result in a half-written dataset.
    for sample in samples:
        source_image = sample["image_path"]
        if not source_image.is_file() or cv2.imread(str(source_image)) is None:
            raise ValueError(f"Image absente ou illisible : {source_image}")
        frame = sample["frame"]
        accepted = []
        for box in sample["boxes"]:
            category = box["class_name"]
            bounds = validate_bbox(box["bbox"], frame["width"], frame["height"])
            for earlier_category, earlier in accepted:
                if category != earlier_category:
                    continue
                ix1, iy1 = max(bounds[0], earlier[0]), max(bounds[1], earlier[1])
                ix2, iy2 = min(bounds[2], earlier[2]), min(bounds[3], earlier[3])
                intersection = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                box_area = (bounds[2] - bounds[0]) * (bounds[3] - bounds[1])
                other_area = (earlier[2] - earlier[0]) * (earlier[3] - earlier[1])
                union = box_area + other_area - intersection
                if union and intersection / union >= .98:
                    raise ValueError(
                        f"Annotation dupliquée dans {sample['video_id']}/{frame['file']} : {category}"
                    )
            accepted.append((category, bounds))
    if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
        raise FileExistsError("Destination d'export non vide : choisir un nouveau dossier")
    destination.mkdir(parents=True, exist_ok=True)
    coco = {s: _coco_structure() for s in ("train", "val", "test")}
    per_split = Counter()
    exported = []
    ann_id = {s: 1 for s in coco}
    img_id = {s: 1 for s in coco}
    for item in sorted(samples, key=lambda x: (x["source_sha256"], x["frame"]["frame_index"])):
        split = groups[item["source_sha256"]]
        frame = item["frame"]
        # Prevent name collision if same video was imported under two names; deduplicate identical hashes & index.
        name = f"{item['source_sha256'][:16]}_{frame['frame_index']:08d}.jpg"
        tgt_img = destination / "images" / split / name
        tgt_lbl = destination / "labels" / split / (Path(name).stem + ".txt")
        if tgt_img.exists():
            continue
        tgt_img.parent.mkdir(parents=True, exist_ok=True)
        tgt_lbl.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(item["image_path"], tgt_img)
        w, h = frame["width"], frame["height"]
        txt = [to_yolo(b["bbox"], w, h, b["class_name"]) for b in item["boxes"]]
        tgt_lbl.write_text("\n".join(txt) + ("\n" if txt else ""), encoding="utf-8")
        image_id = img_id[split]
        coco[split]["images"].append({"id": image_id, "file_name": name,
                                     "width": w, "height": h})
        for b in item["boxes"]:
            x1, y1, x2, y2 = b["bbox"]
            cw, ch = x2 - x1, y2 - y1
            coco[split]["annotations"].append({
                "id": ann_id[split], "image_id": image_id,
                "category_id": CLASSES.index(b["class_name"]) + 1,
                "bbox": [x1, y1, cw, ch], "area": cw * ch, "iscrowd": 0,
            })
            ann_id[split] += 1
        img_id[split] += 1
        per_split[split] += 1
        exported.append({"image": name, "video_sha256": item["source_sha256"],
                         "video_id": item["video_id"], "frame_index": frame["frame_index"],
                         "split": split, "boxes": len(item["boxes"]),
                         "quality_warnings": frame["quality"]["warnings"]})
    # Mandatory train and val/test present because >=3 distinct reviewed sources.
    if not per_split["train"] or not per_split["val"] or not per_split["test"]:
        raise ValueError("Split train/val/test incomplet; ajouter davantage de vidéos annotées")
    for split in coco:
        atomic_json(destination / "annotations" / f"instances_{split}.json", coco[split])
    # Resolve root to absolute path, so data.yaml works when invoked from another folder.
    lines = [f"path: {json.dumps(str(destination), ensure_ascii=False)}",
             "train: images/train", "val: images/val", "test: images/test", "names:"]
    lines.extend(f"  {idx}: {name}" for idx, name in enumerate(CLASSES))
    (destination / "data.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    report = {
        "schema_version": SCHEMA_VERSION, "exported_at": utc_now(),
        "seed": seed, "classes": list(CLASSES),
        "image_counts": dict(per_split), "total_images": len(exported),
        "source_video_groups": len(split_by_group), "video_split_by_sha256": groups,
        "video_group_by_sha256": {
            meta["sha256"]: source_groups[meta["video_id"]] for meta in videos
        },
        "near_duplicate_video_pairs": near_duplicates,
        "objects_per_split": dict(positive_per_split),
        "images": exported,
        "production_eligible": all(
            meta.get("source_origin") == "authorized_real"
            and meta.get("source_authorized")
            and bool(meta.get("usage_rights", "").strip())
            for meta in videos if meta["sha256"] in groups
        ),
        "warnings": [
            "Ce dataset contient des boîtes de contenants, pas des étiquettes espresso/thé/impayé.",
            "Les scènes similaires sont groupées de façon conservatrice par hash perceptuel des frames échantillonnées.",
            "Vérifier la diversité des caméras, l'éclairage et la représentativité avant entraînement.",
        ],
    }
    atomic_json(destination / "dataset_report.json", report)
    atomic_json(destination / "split_manifest.json", {
        "seed": seed,
        "groups": [
            {
                "group_id": group_id,
                "split": split,
                "source_video_ids": sorted(
                    meta["video_id"] for meta in videos
                    if source_groups[meta["video_id"]] == group_id
                ),
                "source_sha256": sorted(
                    meta["sha256"] for meta in videos
                    if source_groups[meta["video_id"]] == group_id
                ),
                "recording_session_ids": sorted({
                    meta.get("recording_session_id", "") for meta in videos
                    if source_groups[meta["video_id"]] == group_id
                    and meta.get("recording_session_id", "")
                }),
            }
            for group_id, split in sorted(split_by_group.items())
        ],
        "near_duplicate_video_pairs": near_duplicates,
    })
    registry_records = {
        meta["video_id"]: _source_record(meta, read_annotations(base, meta["video_id"]))
        for meta in videos if meta["sha256"] in groups
    }
    atomic_json(destination / "source_registry.json", {
        "schema_version": SCHEMA_VERSION, "sources": registry_records
    })
    return report


def zip_export(destination: Path, zip_path: Path) -> Path:
    destination, zip_path = Path(destination).resolve(), Path(zip_path).resolve()
    if destination == zip_path or destination in zip_path.parents:
        raise ValueError("ZIP doit être situé hors du dossier exporté")
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    from zipfile import ZipFile, ZIP_DEFLATED
    with ZipFile(zip_path, "w", compression=ZIP_DEFLATED, compresslevel=4) as zipf:
        for path in sorted(destination.rglob("*")):
            if path.is_file():
                zipf.write(path, path.relative_to(destination))
    return zip_path
