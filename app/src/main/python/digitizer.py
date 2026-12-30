"""Adaptador local: executa o mesmo motor da versão 1.1 sem servidor ou internet."""
import io
import pyembroidery
from PIL import Image
import engine


def generate(input_path, pes_path, preview_path, width_cm, height_cm, colors, spacing_mm, outline):
    with Image.open(input_path) as image:
        pattern = engine.digitize(
            image, float(width_cm), float(height_cm), int(colors),
            float(spacing_mm), bool(outline)
        )
    pyembroidery.write_pes(pattern, pes_path)
    with open(preview_path, "wb") as preview_file:
        preview_file.write(engine.render(pattern))
    return engine.summary(pattern)
