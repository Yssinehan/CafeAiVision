"""Phase 2.7: real core integration tests on disposable synthetic recordings.

These frames are fixtures to validate software behavior, NOT labeled café images
for any benchmark or product claim.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from cafevision_dataset_studio.core import (
    CLASSES,
    dataset_location,
    dataset_statistics,
    export_dataset,
    ingest_video,
    load_json,
    read_annotations,
    set_frame_review,
    source_group_mapping,
    zip_export,
    list_videos,
)


def recording(path: Path, variant: int) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10., (240, 160))
    assert writer.isOpened()
    for idx in range(12):
        frame = np.full((160, 240, 3), (variant * 44) % 240, dtype=np.uint8)
        cv2.rectangle(frame, (15 + idx * 2, 35), (60 + idx * 2, 90),
                      (20, variant * 40, 255 - variant * 25), -1)
        writer.write(frame)
    writer.release()
    return path


def populate_three(tmp_path: Path):
    base = tmp_path / "workspace"
    meta_list = []
    for idx in range(1, 4):
        video = recording(tmp_path / f"scene_{idx}.avi", idx)
        meta = ingest_video(
            video, base, every_seconds=.5, max_frames=3,
            source_allowed=True, suitable_scene=True,
            source_origin="synthetic_test", usage_rights="Synthetic generated fixture",
        )
        class_name = CLASSES[idx - 1]
        first, second = [f["file"] for f in meta["frames"][:2]]
        set_frame_review(base, meta["video_id"], first, reviewed=True,
                         boxes=[{"class_name": class_name, "bbox": [20, 30, 80, 100]}])
        set_frame_review(base, meta["video_id"], second, reviewed=True, boxes=[])
        meta_list.append(meta)
    return base, meta_list


def test_end_to_end_reopen_negative_and_yolo_coco_geometry(tmp_path):
    base, metas = populate_three(tmp_path)
    first = metas[0]
    image_name = first["frames"][0]["file"]
    initial = read_annotations(base, first["video_id"])["frames"][image_name]
    assert initial["reviewed"] and len(initial["boxes"]) == 1
    # Emulate human edit and persistent reload, followed by a deliberately empty verified frame.
    edited = [{"class_name": "cup", "bbox": [30, 25, 95, 115]}]
    set_frame_review(base, first["video_id"], image_name, reviewed=True, boxes=edited)
    assert read_annotations(base, first["video_id"])["frames"][image_name]["boxes"] == edited
    negative_name = first["frames"][1]["file"]
    negative = read_annotations(base, first["video_id"])["frames"][negative_name]
    assert negative["reviewed"] is True
    assert negative["origin"] == "human"
    assert negative["boxes"] == []
    output = tmp_path / "export"
    report = export_dataset(base, output, seed=123)
    assert report["total_images"] == 6
    assert sorted(report["image_counts"].keys()) == ["test", "train", "val"]
    assert report["production_eligible"] is False
    groups = load_json(output / "split_manifest.json")["groups"]
    assert len(groups) == 3
    assert (output / "source_registry.json").is_file()
    for split in ("train", "val", "test"):
        coco = load_json(output / "annotations" / f"instances_{split}.json")
        assert len(coco["images"]) == 2
        assert len(coco["annotations"]) == 1
        annotation = coco["annotations"][0]
        image = next(i for i in coco["images"] if i["id"] == annotation["image_id"])
        label = (output / "labels" / split / f"{Path(image['file_name']).stem}.txt").read_text().strip()
        cls, x, y, w, h = label.split()
        box_x, box_y, box_w, box_h = annotation["bbox"]
        assert int(cls) == annotation["category_id"] - 1
        assert float(x) == pytest.approx((box_x + box_w / 2) / image["width"], abs=1e-7)
        assert float(y) == pytest.approx((box_y + box_h / 2) / image["height"], abs=1e-7)
        assert float(w) == pytest.approx(box_w / image["width"], abs=1e-7)
        assert float(h) == pytest.approx(box_h / image["height"], abs=1e-7)
    zipped = zip_export(output, tmp_path / "portable.zip")
    assert zipped.is_file()
    assert zipped.stat().st_size > 0


def test_same_recording_session_never_leaks_across_splits(tmp_path):
    base = tmp_path / "workspace"
    metas = []
    for idx in (1, 2, 3, 4):
        m = ingest_video(recording(tmp_path / f"scene_{idx}.avi", idx), base,
                         max_frames=1, suitable_scene=True, source_allowed=True,
                         source_origin="synthetic_test", usage_rights="Fixture generated",
                         recording_session_id="same-shoot" if idx < 3 else f"independent-{idx}")
        set_frame_review(base, m["video_id"], m["frames"][0]["file"], reviewed=True,
                         boxes=[{"class_name": "cup", "bbox": [10, 10, 50, 60]}])
        metas.append(m)
    mapping, _ = source_group_mapping(list_videos(base), base)
    assert mapping[metas[0]["video_id"]] == mapping[metas[1]["video_id"]]
    assert len(set(mapping.values())) == 3
    report = export_dataset(base, tmp_path / "export", seed=9)
    first, second = metas[:2]
    split_map = report["video_split_by_sha256"]
    assert split_map[first["sha256"]] == split_map[second["sha256"]]


def test_corrupted_jpeg_refused_before_export_directory_is_created(tmp_path):
    base, metas = populate_three(tmp_path)
    first = metas[0]
    image_name = first["frames"][0]["file"]
    (dataset_location(base, first["video_id"]) / "frames" / image_name).write_bytes(b"corrupted")
    out = tmp_path / "export"
    with pytest.raises(ValueError, match="Image absente ou illisible"):
        export_dataset(base, out)
    assert not out.exists()
    assert dataset_statistics(base)["corrupt_or_missing_images"] >= 1


def test_duplicate_boxes_refused_before_creating_export(tmp_path):
    base, metas = populate_three(tmp_path)
    first = metas[0]
    name = first["frames"][0]["file"]
    boxes = [{"class_name": "cup", "bbox": [10, 12, 65, 74]}] * 2
    set_frame_review(base, first["video_id"], name, reviewed=True, boxes=boxes)
    out = tmp_path / "export"
    with pytest.raises(ValueError, match="Annotation dupliquée"):
        export_dataset(base, out)
    assert not out.exists()
    assert dataset_statistics(base)["duplicate_annotations"] > 0


def test_quality_readiness_is_not_claimed_from_provenance_alone(tmp_path):
    base = tmp_path / "workspace"
    for idx in range(1, 4):
        meta = ingest_video(
            recording(tmp_path / f"scene_{idx}.avi", idx), base,
            source_allowed=True, suitable_scene=True, source_origin="authorized_real",
            usage_rights="Test fixture — pretend rights for unit-testing readiness logic",
            max_frames=1,
        )
        set_frame_review(base, meta["video_id"], meta["frames"][0]["file"],
                         reviewed=True,
                         boxes=[{"class_name": "cup", "bbox": [10, 10, 35, 45]}])
    qc = dataset_statistics(base)
    assert qc["source_rights_verified"] is True
    assert qc["production_eligible"] is False
    assert qc["annotated_frames"] == 3


def test_unverified_sources_fail_export_provenance_gate(tmp_path):
    base, metas = populate_three(tmp_path)
    meta = metas[0]
    meta["source_origin"] = "unverified"
    from cafevision_dataset_studio.core import atomic_json
    atomic_json(dataset_location(base, meta["video_id"]) / "metadata.json", meta)
    with pytest.raises(ValueError, match="Sources non vérifiées"):
        export_dataset(base, tmp_path / "export")
