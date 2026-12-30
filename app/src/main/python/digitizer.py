"""Adaptador local: executa o mesmo motor da versão 1.1 sem servidor ou internet."""
import os
import pyembroidery
from PIL import Image
import engine

MAX_UPLOAD_BYTES = 12 * 1024 * 1024
MAX_PIXELS = 16_000_000


def generate(input_path, pes_path, preview_path, width_cm, height_cm, colors, spacing_mm, outline):
    if os.path.getsize(input_path) > MAX_UPLOAD_BYTES:
        raise ValueError("Imagem muito grande. Limite: 12 MB.")
    with Image.open(input_path) as image:
        if image.width * image.height > MAX_PIXELS:
            raise ValueError("A resolução da imagem é muito alta.")
        pattern = engine.digitize(
            image, float(width_cm), float(height_cm), int(colors),
            float(spacing_mm), bool(outline)
        )
    pyembroidery.write_pes(pattern, pes_path)
    with open(preview_path, "wb") as preview_file:
        preview_file.write(engine.render(pattern))
    return engine.summary(pattern)
