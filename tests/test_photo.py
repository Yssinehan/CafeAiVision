from __future__ import annotations

from io import BytesIO
from types import SimpleNamespace

import pytest
from PIL import Image

from cafevision.photo import (
    MAX_PHOTO_BYTES,
    decode_uploaded_photo,
    predict_photo,
)


def jpeg_bytes(size=(32, 24)):
    buffer = BytesIO()
    Image.new("RGB", size, color=(30, 80, 120)).save(buffer, format="JPEG")
    return buffer.getvalue()


def test_decode_photo_converts_to_rgb_and_resizes_large_dimensions():
    image = decode_uploaded_photo(jpeg_bytes((2000, 1000)))

    assert image.mode == "RGB"
    assert image.size == (1600, 800)


@pytest.mark.parametrize(
    'format_name',
    ('JPEG', 'PNG', 'WEBP', 'HEIF', 'AVIF', 'GIF', 'TIFF', 'BMP', 'DIB', 'JPEG2000',
     'ICO', 'ICNS', 'TGA', 'PCX', 'PPM', 'QOI'),
)
def test_decode_photo_accepts_supported_raster_formats(format_name):
    buffer = BytesIO()
    Image.new('RGB', (32, 32), (30, 80, 120)).save(buffer, format=format_name)

    image = decode_uploaded_photo(buffer.getvalue())

    assert image.mode == 'RGB'
    assert image.size == ((1024, 1024) if format_name == 'ICNS' else (32, 32))
    assert not image.info


def test_decode_photo_uses_first_frame_of_animation():
    first = Image.new('RGB', (32, 24), 'red')
    second = Image.new('RGB', (32, 24), 'green')
    buffer = BytesIO()
    first.save(buffer, format='GIF', save_all=True, append_images=[second])

    image = decode_uploaded_photo(buffer.getvalue())

    assert image.getpixel((0, 0)) == (255, 0, 0)


def test_decode_photo_limits_resolution_before_loading(monkeypatch):
    monkeypatch.setattr('cafevision.photo.MAX_PHOTO_PIXELS', 100)
    with pytest.raises(ValueError, match='résolution'):
        decode_uploaded_photo(jpeg_bytes())


@pytest.mark.parametrize(
    "data, message",
    [
        (b"", "vide"),
        (b"not an image", "image lisible"),
        (b'<svg xmlns="http://www.w3.org/2000/svg"></svg>', 'format pris en charge'),
        (b'%PDF-1.7', 'format pris en charge'),
        (b"x" * (MAX_PHOTO_BYTES + 1), "15 Mo"),
    ],
)
def test_decode_photo_rejects_invalid_or_oversized_input(data, message):
    with pytest.raises(ValueError, match=message):
        decode_uploaded_photo(data)


def test_predict_photo_filters_to_supported_container_classes():
    class FakeModel:
        names = {0: "cup", 1: "person", 2: "glass", 3: "bottle"}

        def predict(self, **kwargs):
            self.kwargs = kwargs
            return [SimpleNamespace()]

    model = FakeModel()
    image = Image.new("RGB", (20, 20))
    result = predict_photo(model, image, confidence=0.4)

    assert isinstance(result, SimpleNamespace)
    assert model.kwargs["source"] is image
    assert model.kwargs["classes"] == [0, 2, 3]
    assert model.kwargs["conf"] == 0.4
    assert model.kwargs["save"] is False


def test_predict_photo_rejects_models_without_supported_classes():
    class FakeModel:
        names = {0: "person"}

    with pytest.raises(ValueError, match="aucune classe de contenant"):
        predict_photo(FakeModel(), Image.new("RGB", (20, 20)), confidence=0.25)
