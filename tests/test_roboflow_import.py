from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest
import yaml
from PIL import Image

from scripts.import_roboflow_yolo import CLASSES, import_roboflow_yolo


def make_dataset(root: Path) -> Path:
    names = [
        "bottle-glass", "bottle-plastic", "cup-disposable", "cup-handle",
        "glass-mug", "glass-normal", "glass-wine", "gym bottle", "tin can",
    ]
    for split in ("train", "valid", "test"):
        image_dir = root / split / "images"
        label_dir = root / split / "labels"
        image_dir.mkdir(parents=True)
        label_dir.mkdir(parents=True)
        image_path = image_dir / f"{split}.jpg"
        Image.new("RGB", (32, 24), color=(20, 40, 60)).save(image_path)
        label_path = label_dir / f"{split}.txt"
        if split == "train":
            label_path.write_text(
                "0 0.5 0.5 0.25 0.5\n"
                "4 0.5 0.5 0.2 0.3\n"
                "8 0.5 0.5 0.1 0.2\n",
                encoding="utf-8",
            )
        elif split == "valid":
            label_path.write_text("6 0.5 0.5 0.25 0.5\n", encoding="utf-8")
        else:
            label_path.write_text("8 0.5 0.5 0.1 0.2\n", encoding="utf-8")
    (root / "data.yaml").write_text(yaml.safe_dump({
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": len(names),
        "names": names,
        "roboflow": {"license": "CC BY 4.0"},
    }, sort_keys=False), encoding="utf-8")
    return root


def test_import_maps_classes_and_keeps_can_images_as_negatives(tmp_path):
    source = make_dataset(tmp_path / "source")
    destination = tmp_path / "normalized"
    report = import_roboflow_yolo(
        source, destination, rights_confirmed=True, rights_note="Rights confirmed by dataset owner"
    )

    assert report["images_per_split"] == {"train": 1, "valid": 1, "test": 1}
    assert report["ignored_tin_can_boxes_per_split"] == {"train": 1, "valid": 0, "test": 1}
    assert report["empty_label_images_per_split"] == {"test": 1}
    assert report["source_license"] == "CC BY 4.0"
    assert (destination / "train/images/train.jpg").is_file()
    assert (destination / "test/images/test.jpg").is_file()
    assert (destination / "test/labels/test.txt").read_text(encoding="utf-8") == ""
    assert (destination / "train/labels/train.txt").read_text(encoding="utf-8").splitlines() == [
        "1 0.5 0.5 0.25 0.5",
        "0 0.5 0.5 0.2 0.3",
    ]
    output_yaml = yaml.safe_load((destination / "data.yaml").read_text(encoding="utf-8"))
    assert "path" not in output_yaml
    assert list(output_yaml["names"].values()) == list(CLASSES)


def test_import_requires_rights_confirmation(tmp_path):
    source = make_dataset(tmp_path / "source")
    with pytest.raises(PermissionError):
        import_roboflow_yolo(
            source, tmp_path / "normalized", rights_confirmed=False, rights_note="not confirmed"
        )


def test_import_rejects_unknown_class_before_writing(tmp_path):
    source = make_dataset(tmp_path / "source")
    config_path = source / "data.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config["names"][0] = "unknown-container"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    destination = tmp_path / "normalized"

    with pytest.raises(ValueError, match="Classe source non prévue"):
        import_roboflow_yolo(
            source, destination, rights_confirmed=True, rights_note="Rights confirmed"
        )
    assert not destination.exists()


def test_import_rejects_out_of_bounds_boxes(tmp_path):
    source = make_dataset(tmp_path / "source")
    (source / "train/labels/train.txt").write_text(
        "0 0.99 0.5 0.2 0.5\n", encoding="utf-8"
    )

    with pytest.raises(ValueError, match="hors image"):
        import_roboflow_yolo(
            source, tmp_path / "normalized", rights_confirmed=True, rights_note="Rights confirmed"
        )


def test_import_counts_explicitly_allowed_unlabeled_images(tmp_path):
    source = make_dataset(tmp_path / "source")
    (source / "valid/labels/valid.txt").unlink()

    report = import_roboflow_yolo(
        source,
        tmp_path / "normalized",
        rights_confirmed=True,
        rights_note="Rights confirmed",
        allow_unlabeled=True,
    )

    assert report["unlabeled_images_per_split"] == {"valid": 1}
    assert (tmp_path / "normalized/valid/labels/valid.txt").read_text(encoding="utf-8") == ""


def test_import_rejects_unreadable_images_before_writing(tmp_path):
    source = make_dataset(tmp_path / "source")
    (source / "train/images/train.jpg").write_bytes(b"not an image")
    destination = tmp_path / "normalized"

    with pytest.raises(ValueError, match="Image absente ou illisible"):
        import_roboflow_yolo(
            source, destination, rights_confirmed=True, rights_note="Rights confirmed"
        )
    assert not destination.exists()


def test_import_shortens_filenames_when_output_path_is_too_long(tmp_path):
    source = make_dataset(tmp_path / "source")
    image_dir = source / "train/images"
    label_dir = source / "train/labels"
    long_name = "long-" + "x" * 120 + ".jpg"
    (image_dir / "train.jpg").rename(image_dir / long_name)
    (label_dir / "train.txt").rename(label_dir / Path(long_name).with_suffix(".txt"))

    report = import_roboflow_yolo(
        source,
        tmp_path / "normalized",
        rights_confirmed=True,
        rights_note="Rights confirmed",
    )

    renamed = report["shortened_filenames"]
    assert len(renamed) == 1
    output_image = tmp_path / "normalized/train/images" / renamed[0]["output"]
    output_label = tmp_path / "normalized/train/labels" / Path(renamed[0]["output"]).with_suffix(".txt")
    assert output_image.is_file()
    assert output_label.is_file()


def test_zip_import_report_references_the_source_archive(tmp_path):
    source = make_dataset(tmp_path / "source")
    archive = tmp_path / "source.zip"
    with zipfile.ZipFile(archive, "w") as zipped:
        for path in source.rglob("*"):
            if path.is_file():
                zipped.write(path, path.relative_to(source))

    report = import_roboflow_yolo(
        archive,
        tmp_path / "normalized",
        rights_confirmed=True,
        rights_note="Rights confirmed",
    )

    assert report["source_dataset"] == str(archive.resolve())
    saved_report = json.loads(
        (tmp_path / "normalized/import_report.json").read_text(encoding="utf-8")
    )
    assert saved_report["source_dataset"] == str(archive.resolve())
