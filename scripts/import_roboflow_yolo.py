from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import stat
import tempfile
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

from PIL import Image, UnidentifiedImageError
import yaml

CLASSES = ("cup", "bottle", "glass")
CLASS_MAPPING = {
    "bottle-glass": "bottle",
    "bottle-plastic": "bottle",
    "gym bottle": "bottle",
    "cup-disposable": "cup",
    "cup-handle": "cup",
    "glass-mug": "cup",
    "glass-normal": "glass",
    "glass-wine": "glass",
    "tin can": None,
}
IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".webp"}
SPLIT_ALIASES = {
    "train": ("train",),
    "valid": ("val", "valid", "validation"),
    "test": ("test",),
}
MAX_OUTPUT_PATH_LENGTH = 240


def _inside(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


def _safe_extract(archive: Path, destination: Path) -> None:
    with zipfile.ZipFile(archive) as zip_file:
        for member in zip_file.infolist():
            path = PurePosixPath(member.filename)
            if path.is_absolute() or ".." in path.parts or (path.parts and ":" in path.parts[0]):
                raise ValueError(f"Chemin dangereux dans l'archive : {member.filename}")
            if stat.S_ISLNK(member.external_attr >> 16):
                raise ValueError(f"Lien symbolique interdit dans l'archive : {member.filename}")
            target = (destination / Path(*path.parts)).resolve()
            if not _inside(target, destination.resolve()):
                raise ValueError(f"Chemin hors archive : {member.filename}")
        zip_file.extractall(destination)


def _find_yaml(root: Path) -> Path:
    direct = root / "data.yaml"
    if direct.is_file():
        return direct
    candidates = sorted(root.rglob("data.yaml"))
    if len(candidates) != 1:
        raise ValueError(f"Il faut exactement un data.yaml ; trouvé : {len(candidates)}")
    return candidates[0]


def _class_names(value: object) -> list[str]:
    if isinstance(value, list):
        names = value
    elif isinstance(value, dict):
        try:
            names = [name for _, name in sorted(
                ((int(index), name) for index, name in value.items()), key=lambda pair: pair[0]
            )]
        except (TypeError, ValueError) as exc:
            raise ValueError("Format des noms de classes invalide dans data.yaml") from exc
    else:
        raise ValueError("data.yaml doit définir les noms des classes")
    if not names or any(not isinstance(name, str) or not name.strip() for name in names):
        raise ValueError("Noms de classes vides ou invalides dans data.yaml")
    return names


def _resolve_split_dirs(
    split_value: object,
    split_name: str,
    config: dict,
    yaml_dir: Path,
    source_root: Path,
) -> list[Path]:
    values = split_value if isinstance(split_value, list) else [split_value]
    if not values or any(not isinstance(value, str) for value in values):
        raise ValueError(f"Chemin du split {split_name} invalide dans data.yaml")
    configured_base = config.get("path", ".")
    base = Path(configured_base)
    if not base.is_absolute():
        base = yaml_dir / base
    bases = [base, yaml_dir]
    resolved_dirs = []
    for value in values:
        raw = Path(value)
        candidates = [raw] if raw.is_absolute() else [candidate / raw for candidate in bases]
        if not raw.is_absolute():
            stripped = Path(*(part for part in raw.parts if part not in {"..", "."}))
            candidates.append(yaml_dir / stripped)
            candidates.extend((source_root / split_name / "images",
                               source_root / "images" / split_name))
        found = next((
            candidate.resolve() for candidate in candidates
            if candidate.exists() and candidate.is_dir()
            and _inside(candidate.resolve(), source_root.resolve())
        ), None)
        if found is None:
            raise ValueError(f"Dossier d'images introuvable pour le split {split_name}: {value}")
        resolved_dirs.append(found)
    return resolved_dirs


def _label_path(image: Path, image_root: Path) -> Path:
    relative = image.relative_to(image_root)
    parts = image_root.parts
    image_positions = [index for index, part in enumerate(parts) if part.casefold() == "images"]
    if image_positions:
        index = image_positions[-1]
        prefix = Path(*parts[:index])
        suffix = Path(*parts[index + 1:])
        labels_root = prefix / "labels" / suffix
    else:
        labels_root = image_root.parent / "labels"
    return labels_root / relative.with_suffix(".txt")


def _image_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _shorten_output_relative(
    relative: Path,
    image_root: Path,
    label_root: Path,
) -> Path:
    image_path = image_root / relative
    label_path = label_root / relative.with_suffix(".txt")
    if max(len(str(image_path)), len(str(label_path))) <= MAX_OUTPUT_PATH_LENGTH:
        return relative

    extension = relative.suffix
    marker = "-" + hashlib.sha256(relative.as_posix().encode("utf-8")).hexdigest()[:12]
    parent_length = max(
        len(str(image_root / relative.parent)),
        len(str(label_root / relative.parent)),
    )
    name_length = MAX_OUTPUT_PATH_LENGTH - parent_length - 1
    prefix_length = name_length - len(marker) - len(extension)
    if prefix_length < 1:
        raise ValueError(f"Chemin de destination trop long pour Windows : {relative}")

    shortened = relative.with_name(
        relative.stem[:prefix_length] + marker + extension
    )
    shortened_image = image_root / shortened
    shortened_label = label_root / shortened.with_suffix(".txt")
    if max(len(str(shortened_image)), len(str(shortened_label))) > MAX_OUTPUT_PATH_LENGTH:
        raise ValueError(f"Chemin de destination trop long pour Windows : {relative}")
    return shortened


def _map_label_file(path: Path, class_ids: list[int | None]) -> tuple[list[str], int]:
    mapped = []
    ignored = 0
    if not path.is_file():
        raise FileNotFoundError(f"Annotation YOLO absente : {path}")
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 5:
            raise ValueError(f"Annotation YOLO invalide dans {path}:{line_number}")
        try:
            class_id = int(fields[0])
            coordinates = [float(value) for value in fields[1:]]
        except ValueError as exc:
            raise ValueError(f"Valeur YOLO invalide dans {path}:{line_number}") from exc
        if class_id < 0 or class_id >= len(class_ids):
            raise ValueError(f"Classe hors limites dans {path}:{line_number}")
        if not all(math.isfinite(value) for value in coordinates):
            raise ValueError(f"Coordonnées non finies dans {path}:{line_number}")
        x_center, y_center, width, height = coordinates
        tolerance = 1e-6
        if (width <= 0 or height <= 0 or width > 1 or height > 1
                or x_center < 0 or x_center > 1 or y_center < 0 or y_center > 1
                or x_center - width / 2 < -tolerance
                or y_center - height / 2 < -tolerance
                or x_center + width / 2 > 1 + tolerance
                or y_center + height / 2 > 1 + tolerance):
            raise ValueError(f"Boîte YOLO hors image dans {path}:{line_number}")
        target_id = class_ids[class_id]
        if target_id is None:
            ignored += 1
        else:
            mapped.append(" ".join([str(target_id), *fields[1:]]))
    return mapped, ignored


def _convert_directory(
    source_root: Path,
    destination: Path,
    *,
    rights_note: str,
    allow_unlabeled: bool,
    source_reference: str | None = None,
) -> dict:
    yaml_path = _find_yaml(source_root)
    yaml_dir = yaml_path.parent.resolve()
    config = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("Contenu data.yaml invalide")

    source_names = _class_names(config.get("names"))
    source_class_ids = []
    normalized_mapping = {name.casefold(): target for name, target in CLASS_MAPPING.items()}
    for name in source_names:
        target = normalized_mapping.get(name.strip().casefold())
        if name.strip().casefold() not in normalized_mapping:
            raise ValueError(f"Classe source non prévue : {name}")
        source_class_ids.append(CLASSES.index(target) if target is not None else None)

    split_roots: dict[str, list[Path]] = {}
    for output_split, aliases in SPLIT_ALIASES.items():
        present = [alias for alias in aliases if config.get(alias) is not None]
        if len(present) > 1:
            raise ValueError(f"Plusieurs chemins déclarés pour le split {output_split}: {present}")
        if present:
            split_roots[output_split] = _resolve_split_dirs(
                config[present[0]], present[0], config, yaml_dir, source_root.resolve()
            )
    if "train" not in split_roots or "valid" not in split_roots:
        raise ValueError("data.yaml doit contenir les splits train et val/valid")

    records = []
    missing_labels = []
    missing_label_counts = Counter()
    destinations_seen = set()
    for split, image_roots in split_roots.items():
        for image_root in image_roots:
            for image in sorted(path for path in image_root.rglob("*")
                                if path.is_file() and path.suffix.casefold() in IMAGE_EXTENSIONS):
                relative = image.relative_to(image_root)
                key = (split, relative.as_posix().casefold())
                if key in destinations_seen:
                    raise ValueError(f"Chemin d'image dupliqué dans le split {split}: {relative}")
                destinations_seen.add(key)
                label_path = _label_path(image, image_root)
                if not label_path.is_file():
                    if not allow_unlabeled:
                        missing_labels.append(str(label_path))
                    else:
                        missing_label_counts[split] += 1
                    mapped_boxes = []
                    ignored = 0
                else:
                    mapped_boxes, ignored = _map_label_file(label_path, source_class_ids)
                records.append({
                    "split": split, "image": image, "relative": relative,
                    "boxes": mapped_boxes, "ignored_tin_can_boxes": ignored,
                })
    if missing_labels:
        raise ValueError(
            f"{len(missing_labels)} image(s) sans fichier d'annotation ; "
            "utiliser --allow-unlabeled seulement si ces images sont volontairement négatives. "
            f"Exemple : {missing_labels[0]}"
        )
    if not records:
        raise ValueError("Aucune image trouvée dans les splits")

    split_counts = Counter(record["split"] for record in records)
    boxes_per_class = Counter()
    empty_images = Counter()
    ignored_can = Counter()
    hashes_by_split: dict[str, set[str]] = {split: set() for split in split_roots}
    for record in records:
        try:
            with Image.open(record["image"]) as image:
                image.verify()
        except (OSError, UnidentifiedImageError) as exc:
            raise ValueError(f"Image absente ou illisible : {record['image']}") from exc
        if not record["boxes"]:
            empty_images[record["split"]] += 1
        for box in record["boxes"]:
            boxes_per_class[CLASSES[int(box.split()[0])]] += 1
        ignored_can[record["split"]] += record["ignored_tin_can_boxes"]
        digest = _image_sha256(record["image"])
        record["sha256"] = digest
        hashes_by_split[record["split"]].add(digest)
    duplicate_hashes_across_splits = sum(
        1 for first_split, first_hashes in hashes_by_split.items()
        for second_split, second_hashes in hashes_by_split.items()
        if first_split < second_split for _ in first_hashes & second_hashes
    )

    destination = destination.resolve()
    if destination.exists():
        raise FileExistsError(f"La destination existe déjà : {destination}")
    if _inside(destination, source_root.resolve()):
        raise ValueError("La destination doit être située hors du dataset source")
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=destination.name + ".tmp-", dir=destination.parent))
    try:
        shortened_filenames = []
        output_paths_seen = set()
        for record in records:
            split = record["split"]
            output_split = "valid" if split == "valid" else split
            image_root = staging / output_split / "images"
            label_root = staging / output_split / "labels"
            output_relative = _shorten_output_relative(
                record["relative"], image_root, label_root
            )
            output_key = (output_split, output_relative.as_posix().casefold())
            if output_key in output_paths_seen:
                raise ValueError(
                    f"Collision de noms après raccourcissement : {output_relative}"
                )
            output_paths_seen.add(output_key)
            if output_relative != record["relative"]:
                shortened_filenames.append({
                    "split": split,
                    "source": record["relative"].as_posix(),
                    "output": output_relative.as_posix(),
                })
            image_out = image_root / output_relative
            label_out = label_root / output_relative.with_suffix(".txt")
            image_out.parent.mkdir(parents=True, exist_ok=True)
            label_out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(record["image"], image_out)
            label_out.write_text(
                "\n".join(record["boxes"]) + ("\n" if record["boxes"] else ""),
                encoding="utf-8",
            )

        output_config = {
            "train": "train/images",
            "val": "valid/images",
            "nc": len(CLASSES),
            "names": {index: name for index, name in enumerate(CLASSES)},
        }
        if "test" in split_roots:
            output_config["test"] = "test/images"
        (staging / "data.yaml").write_text(
            yaml.safe_dump(output_config, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
        report = {
            "source_dataset": source_reference or str(yaml_path),
            "source_license": config.get("license")
                or (config.get("roboflow", {}).get("license")
                    if isinstance(config.get("roboflow"), dict) else None),
            "rights_confirmation": rights_note,
            "source_classes": source_names,
            "class_mapping": CLASS_MAPPING,
            "classes": list(CLASSES),
            "images_per_split": dict(split_counts),
            "empty_label_images_per_split": dict(empty_images),
            "unlabeled_images_per_split": dict(missing_label_counts),
            "shortened_filenames": shortened_filenames,
            "boxes_per_class": dict(boxes_per_class),
            "ignored_tin_can_boxes_per_split": dict(ignored_can),
            "exact_duplicate_images_across_splits": duplicate_hashes_across_splits,
            "warnings": (
                ["Des images identiques apparaissent dans plusieurs splits; vérifier la fuite train/val/test."]
                if duplicate_hashes_across_splits else []
            ),
        }
        (staging / "import_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        for name in ("README.dataset.txt", "README.roboflow.txt", "LICENSE", "license.txt"):
            metadata = yaml_dir / name
            if metadata.is_file():
                shutil.copy2(metadata, staging / name)
        staging.replace(destination)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise
    return report


def import_roboflow_yolo(
    source: Path,
    destination: Path,
    *,
    rights_confirmed: bool,
    rights_note: str,
    allow_unlabeled: bool = False,
) -> dict:
    if not rights_confirmed:
        raise PermissionError("Confirmer les droits d'utilisation avant l'import")
    if not rights_note.strip():
        raise ValueError("Documenter la licence ou la confirmation des droits")
    source = Path(source).resolve()
    destination = Path(destination).resolve()
    if not source.exists():
        raise FileNotFoundError(source)
    if source.is_dir():
        return _convert_directory(
            source, destination, rights_note=rights_note.strip(),
            allow_unlabeled=allow_unlabeled,
        )
    if source.suffix.casefold() != ".zip":
        raise ValueError("La source doit être un dossier ou une archive ZIP Roboflow")
    with tempfile.TemporaryDirectory(prefix="cafevision-roboflow-") as temp_name:
        extraction_root = Path(temp_name).resolve()
        _safe_extract(source, extraction_root)
        yaml_path = _find_yaml(extraction_root)
        return _convert_directory(
            yaml_path.parent, destination, rights_note=rights_note.strip(),
            allow_unlabeled=allow_unlabeled, source_reference=str(source),
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Importe un export YOLO Roboflow en regroupant les classes CaféVision."
    )
    parser.add_argument("source", type=Path, help="Dossier exporté ou ZIP Roboflow")
    parser.add_argument("destination", type=Path, help="Nouveau dossier de sortie")
    parser.add_argument("--rights-confirmed", action="store_true", required=True)
    parser.add_argument("--rights-note", required=True, help="Note de licence/droits")
    parser.add_argument("--allow-unlabeled", action="store_true",
                        help="Autoriser les images sans fichier label comme exemples négatifs")
    args = parser.parse_args(argv)
    report = import_roboflow_yolo(
        args.source, args.destination, rights_confirmed=args.rights_confirmed,
        rights_note=args.rights_note, allow_unlabeled=args.allow_unlabeled,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
