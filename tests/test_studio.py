from __future__ import annotations

import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from cafevision_dataset_studio.core import (
    CLASSES, dataset_location, dataset_statistics, export_dataset, frame_quality, ingest_image,
    group_video_splits, ingest_video as _ingest_video, list_videos, load_json, read_annotations,
    sampled_indices, set_frame_review, to_yolo, validate_bbox, video_digest, video_metadata,
    zip_export,
)


def ingest_video(*args, **kwargs):
    # Test fixtures are explicitly synthetic, never falsely presented as real café footage.
    kwargs.setdefault("source_origin", "synthetic_test")
    kwargs.setdefault("usage_rights", "Generated test fixture — no external footage")
    return _ingest_video(*args, **kwargs)


def make_video(path: Path, *, variant: int = 1, n: int = 12) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 6.0, (128, 96))
    assert writer.isOpened(), "OpenCV test codec MJPG unavailable"
    for i in range(n):
        frame = np.full((96, 128, 3), (variant * 29) % 255, dtype=np.uint8)
        cv2.rectangle(frame, (10 + i * 3, 20), (30 + i * 3, 47),
                      ((variant * 63) % 255, (variant * 13) % 255, 200), -1)
        writer.write(frame)
    writer.release()
    return path


def make_image(path: Path, *, variant: int = 1) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (128, 96), color=(variant * 29 % 255, 80, 120)).save(path)
    return path


@pytest.fixture
def three_videos(tmp_path):
    videos = []
    for i in (1, 2, 3):
        videos.append(make_video(tmp_path / f"cafe_{i}.avi", variant=i))
    return videos


def test_sampling_regular():
    assert sampled_indices(100, 10., 1., 100) == list(range(0, 100, 10))
    assert sampled_indices(100, 10., 1., 3) == [0, 10, 20]


@pytest.mark.parametrize("fps, step, max_frames", [(0, 1, 4), (20, 0, 4), (20, 1, 0)])
def test_sampling_rejects_bad_input(fps, step, max_frames):
    with pytest.raises(ValueError):
        sampled_indices(100, fps, step, max_frames)


def test_quality_has_warning():
    frame = np.zeros((30, 30, 3), dtype=np.uint8)
    out = frame_quality(frame)
    assert "sombre" in out["warnings"]
    assert "floue_possible" in out["warnings"]


def test_video_metadata_and_digest(three_videos):
    data = video_metadata(three_videos[0])
    assert data["total_frames"] == 12
    assert data["width"] == 128 and data["height"] == 96
    assert len(video_digest(three_videos[0])) == 64
    assert video_digest(three_videos[0]) != video_digest(three_videos[1])


def test_ingest_requires_authorization(three_videos, tmp_path):
    with pytest.raises(PermissionError):
        ingest_video(three_videos[0], tmp_path / "work")


def test_ingest_extracts_and_stores(three_videos, tmp_path):
    base = tmp_path / "work"
    meta = ingest_video(three_videos[0], base, source_allowed=True, suitable_scene=True,
                        every_seconds=.5, max_frames=4)
    assert len(meta["frames"]) == 4
    assert meta["source_authorized"] is True
    assert (dataset_location(base, meta["video_id"]) / "metadata.json").exists()
    assert len(list_videos(base)) == 1


def test_ingest_preserves_manual_annotation(three_videos, tmp_path):
    base = tmp_path / "work"
    meta = ingest_video(three_videos[0], base, source_allowed=True, max_frames=3)
    fname = meta["frames"][0]["file"]
    set_frame_review(base, meta["video_id"], fname, reviewed=True,
                     boxes=[{"class_name": "cup", "bbox": [2, 3, 40, 50]}])
    ingest_video(three_videos[0], base, source_allowed=True, max_frames=3)
    assert read_annotations(base, meta["video_id"])["frames"][fname]["reviewed"]
    assert read_annotations(base, meta["video_id"])["frames"][fname]["boxes"][0]["class_name"] == "cup"


def test_image_ingest_requires_authorization(tmp_path):
    image = make_image(tmp_path / "example.jpg")
    with pytest.raises(PermissionError):
        ingest_image(image, tmp_path / "work")


def test_image_ingest_stores_single_frame_and_preserves_annotations(tmp_path):
    image = make_image(tmp_path / "example.jpg")
    base = tmp_path / "work"
    meta = ingest_image(image, base, source_allowed=True, source_origin="synthetic_test",
                        usage_rights="Generated test image")
    assert len(meta["frames"]) == 1
    assert meta["info"]["width"] == 128 and meta["info"]["height"] == 96
    assert (dataset_location(base, meta["video_id"]) / "frames" / meta["frames"][0]["file"]).exists()
    set_frame_review(base, meta["video_id"], meta["frames"][0]["file"], reviewed=True,
                     boxes=[{"class_name": "cup", "bbox": [2, 3, 40, 50]}])
    ingest_image(image, base, source_allowed=True, source_origin="synthetic_test",
                 usage_rights="Generated test image")
    assert read_annotations(base, meta["video_id"])["frames"][meta["frames"][0]["file"]]["reviewed"]


def test_set_review_supports_verified_empty(three_videos, tmp_path):
    base = tmp_path / "work"
    meta = ingest_video(three_videos[0], base, source_allowed=True, max_frames=1)
    frame = meta["frames"][0]["file"]
    res = set_frame_review(base, meta["video_id"], frame, reviewed=True, boxes=[])
    assert res["reviewed"] is True and res["boxes"] == []
    stats = dataset_statistics(base)
    assert stats["reviewed_empty"] == 1


def test_invalid_class_rejected(three_videos, tmp_path):
    base = tmp_path / "work"
    meta = ingest_video(three_videos[0], base, source_allowed=True, max_frames=1)
    with pytest.raises(ValueError, match="Classe inconnue"):
        set_frame_review(base, meta["video_id"], meta["frames"][0]["file"], reviewed=True,
                         boxes=[{"class_name": "espresso", "bbox": [1, 1, 10, 10]}])


@pytest.mark.parametrize("bbox", [[0, 0, 0, 5], [-1, 0, 5, 5], [0, 0, 200, 5],
                                   [0, 10, 10, 5], [0, 0, float('nan'), 5]])
def test_invalid_bbox_rejected(bbox):
    with pytest.raises(ValueError):
        validate_bbox(bbox, 128, 96)


def test_yolo_normalization():
    line = to_yolo([20, 10, 60, 30], 100, 80, "cup")
    assert line == "0 0.40000000 0.25000000 0.40000000 0.25000000"


def test_split_requires_three_videos():
    with pytest.raises(ValueError, match="Au moins 3"):
        group_video_splits(["a", "b", "a"])


def test_split_is_grouped_and_deterministic():
    source = ["d", "a", "b", "c", "a"]
    one = group_video_splits(source, seed=12)
    assert one == group_video_splits(source[::-1], seed=12)
    assert set(one.values()) == {"train", "val", "test"}


def test_unreviewed_frames_not_exported(three_videos, tmp_path):
    base = tmp_path / "work"
    for video in three_videos:
        ingest_video(video, base, source_allowed=True, suitable_scene=True, max_frames=2)
    with pytest.raises(ValueError, match="Aucune image revue"):
        export_dataset(base, tmp_path / "export")


def test_export_requires_three_distinct_video_hashes(three_videos, tmp_path):
    base = tmp_path / "work"
    meta = ingest_video(three_videos[0], base, source_allowed=True, suitable_scene=True, max_frames=2)
    # Copying video to a new filename does not constitute a new independent source.
    copy = tmp_path / "copy.avi"
    shutil.copy2(three_videos[0], copy)
    second = ingest_video(copy, base, source_allowed=True, suitable_scene=True, max_frames=1)
    for item in (meta, second):
        set_frame_review(base, item["video_id"], item["frames"][0]["file"], reviewed=True,
                         boxes=[{"class_name": "cup", "bbox": [3, 5, 33, 40]}])
    with pytest.raises(ValueError, match="Au moins 3"):
        export_dataset(base, tmp_path / "export")


def setup_three_video_annotations(three_videos, tmp_path):
    base = tmp_path / "work"
    for idx, video in enumerate(three_videos):
        meta = ingest_video(video, base, source_allowed=True, suitable_scene=True, max_frames=2)
        fname1, fname2 = [frame["file"] for frame in meta["frames"]]
        set_frame_review(base, meta["video_id"], fname1, reviewed=True,
                         boxes=[{"class_name": CLASSES[idx], "bbox": [10, 20, 50, 70]}])
        set_frame_review(base, meta["video_id"], fname2, reviewed=True, boxes=[])
    return base


def test_export_yolo_coco_and_negative_labels(three_videos, tmp_path):
    base = setup_three_video_annotations(three_videos, tmp_path)
    dest = tmp_path / "export"
    result = export_dataset(base, dest, seed=42)
    assert result["total_images"] == 6
    assert set(result["image_counts"]) == {"train", "val", "test"}
    assert all((dest / "images" / split).is_dir() for split in ("train", "val", "test"))
    assert "names:" in (dest / "data.yaml").read_text()
    categories = load_json(dest / "annotations" / "instances_train.json")["categories"]
    assert [category["name"] for category in categories] == list(CLASSES)
    assert len(list(dest.rglob("labels/**/*.txt"))) == 6
    assert sum(not f.read_text() for f in (dest / "labels").rglob("*.txt")) == 3
    assert sum(len(load_json(dest / "annotations" / f"instances_{split}.json")["annotations"])
               for split in ("train", "val", "test")) == 3
    seen = {}
    for record in result["images"]:
        hash_ = record["video_sha256"]
        assert hash_ not in seen or seen[hash_] == record["split"]
        seen[hash_] = record["split"]


def test_export_refuses_nonempty_destination(three_videos, tmp_path):
    base = setup_three_video_annotations(three_videos, tmp_path)
    dest = tmp_path / "export"
    dest.mkdir()
    (dest / "existing.txt").write_text("keep")
    with pytest.raises(FileExistsError):
        export_dataset(base, dest)
    assert (dest / "existing.txt").read_text() == "keep"


def test_export_refuses_destination_inside_source(three_videos, tmp_path):
    base = setup_three_video_annotations(three_videos, tmp_path)
    with pytest.raises(ValueError):
        export_dataset(base, base / "exports")


def test_zip_is_portable(three_videos, tmp_path):
    base = setup_three_video_annotations(three_videos, tmp_path)
    dest = tmp_path / "export"
    export_dataset(base, dest)
    zip_file = zip_export(dest, tmp_path / "archive.zip")
    from zipfile import ZipFile
    with ZipFile(zip_file) as z:
        assert "data.yaml" in z.namelist()
        assert "dataset_report.json" in z.namelist()


def test_unmarked_videos_are_excluded(three_videos, tmp_path):
    base = tmp_path / "work"
    for video in three_videos:
        meta = ingest_video(video, base, source_allowed=True, suitable_scene=False, max_frames=1)
        set_frame_review(base, meta["video_id"], meta["frames"][0]["file"], reviewed=True, boxes=[])
    with pytest.raises(ValueError, match="Aucune image revue"):
        export_dataset(base, tmp_path / "export")
    with pytest.raises(ValueError, match="Aucun objet annoté"):
        export_dataset(base, tmp_path / "with_unsuitable", include_unsuitable=True)
    # Once all three sources have at least one positive object, explicit override works.
    for meta in list_videos(base):
        set_frame_review(base, meta["video_id"], meta["frames"][0]["file"], reviewed=True,
                         boxes=[{"class_name": "cup", "bbox": [3, 4, 20, 30]}])
    assert export_dataset(base, tmp_path / "with_unsuitable", include_unsuitable=True)["total_images"] == 3


def test_cli_stats(tmp_path):
    from cafevision_dataset_studio.cli import main
    assert main(["stats", "--workspace", str(tmp_path / "no_data")]) == 0


def test_export_rejects_split_with_only_empty_frames(three_videos, tmp_path):
    base = tmp_path / "work"
    for index, video in enumerate(three_videos):
        meta = ingest_video(video, base, source_allowed=True, suitable_scene=True, max_frames=1)
        boxes = [{"class_name": "cup", "bbox": [10, 10, 20, 25]}] if index == 0 else []
        set_frame_review(base, meta["video_id"], meta["frames"][0]["file"], reviewed=True, boxes=boxes)
    with pytest.raises(ValueError, match="Aucun objet annoté"):
        export_dataset(base, tmp_path / "export")
