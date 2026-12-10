"""In-memory image decoding and YOLO inference for still photos."""
from __future__ import annotations

from collections.abc import Mapping
from io import BytesIO
from struct import error as StructError
from typing import Any

from PIL import Image, ImageOps
from pillow_heif import register_heif_opener

from .detection import COCO_CONTAINER_CLASSES

MAX_PHOTO_BYTES = 15 * 1024 * 1024
MAX_PHOTO_PIXELS = 30_000_000
MAX_PHOTO_DIMENSION = 1600
PHOTO_FORMATS = (
    'JPEG', 'PNG', 'WEBP', 'HEIF', 'AVIF', 'GIF', 'TIFF', 'BMP', 'DIB',
    'JPEG2000', 'ICO', 'ICNS', 'TGA', 'PCX', 'PPM', 'QOI',
)

register_heif_opener(
    thumbnails=False,
    depth_images=False,
    aux_images=False,
    decode_threads=1,
)


def _limit_resolution(image: Image.Image) -> None:
    if not 0 < image.width * image.height <= MAX_PHOTO_PIXELS:
        raise Image.DecompressionBombError()


def decode_uploaded_photo(data: bytes) -> Image.Image:
    if not data:
        raise ValueError('La photo est vide.')
    if len(data) > MAX_PHOTO_BYTES:
        raise ValueError('La photo dépasse la limite de 15 Mo.')

    try:
        with Image.open(BytesIO(data), formats=PHOTO_FORMATS) as source:
            _limit_resolution(source)
            source.load()
            _limit_resolution(source)
            image = ImageOps.exif_transpose(source).convert('RGB')
            image.thumbnail((MAX_PHOTO_DIMENSION, MAX_PHOTO_DIMENSION))
            image.info.clear()
            return image
    except Image.DecompressionBombError as exc:
        raise ValueError('La résolution de la photo dépasse 30 mégapixels.') from exc
    except (EOFError, OSError, SyntaxError, ValueError, OverflowError, StructError, RuntimeError) as exc:
        raise ValueError(
            'Le fichier ne contient pas une image lisible dans un format pris en charge.'
        ) from exc


def predict_photo(
    model: Any, image: Image.Image, *, confidence: float, image_size: int = 640,
) -> Any:
    if not 0 < confidence <= 1:
        raise ValueError('Le seuil de confiance doit être compris entre 0 et 1.')

    names = model.names
    class_names = names.items() if isinstance(names, Mapping) else enumerate(names)
    class_ids = [
        int(class_id)
        for class_id, name in class_names
        if str(name).lower().strip() in COCO_CONTAINER_CLASSES
    ]
    if not class_ids:
        raise ValueError(
            'Le modèle ne contient aucune classe de contenant reconnue '
            '(cup, bottle, glass ou wine glass).'
        )

    results = model.predict(
        source=image,
        conf=confidence,
        imgsz=image_size,
        classes=class_ids,
        verbose=False,
        save=False,
    )
    if not results:
        raise RuntimeError("Le modèle n'a retourné aucun résultat d'analyse.")
    return results[0]
