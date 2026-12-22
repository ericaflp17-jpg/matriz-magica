from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import Response, FileResponse
from PIL import Image
import io
import pyembroidery

app = FastAPI(title="Matriz Mágica - Engine PES", version="0.4.0")

@app.get("/")
def home():
    return FileResponse("index.html")

MAX_CM = 10.0
MAX_PIXELS = 16_000_000
WHITE_CUTOFF = 246


def _is_background(rgb):
    return min(rgb) >= WHITE_CUTOFF


def raster_to_pattern(img: Image.Image, width_cm: float, height_cm: float, color_count: int, row_spacing_mm: float):
    """Create a basic color-separated raster-fill PES pattern.

    This is an experimental fill digitizer, not a replacement for professional
    object-based digitizing. Near-white background pixels are excluded before
    palette generation so they cannot consume a thread color.
    """
    width_mm, height_mm = width_cm * 10.0, height_cm * 10.0
    target_w = max(30, min(600, int(width_mm * 3)))
    target_h = max(30, min(600, int(height_mm * 3)))

    rgba = img.convert("RGBA")
    white = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    white.alpha_composite(rgba)
    rgb_img = white.convert("RGB")
    rgb_img.thumbnail((target_w, target_h), Image.Resampling.LANCZOS)

    canvas = Image.new("RGB", (target_w, target_h), (255, 255, 255))
    ox = (target_w - rgb_img.width) // 2
    oy = (target_h - rgb_img.height) // 2
    canvas.paste(rgb_img, (ox, oy))

    # Build the palette from foreground pixels only; the white background
    # must not take one of the user's requested embroidery thread colors.
    source_pixels = list(canvas.getdata())
    foreground_pixels = [px for px in source_pixels if not _is_background(px)]
    if not foreground_pixels:
        raise ValueError("A imagem parece estar vazia ou sem áreas coloridas.")

    sample = Image.new("RGB", (len(foreground_pixels), 1))
    sample.putdata(foreground_pixels)
    sample_quant = sample.quantize(colors=color_count, method=Image.Quantize.MEDIANCUT)
    raw_palette = sample_quant.getpalette()[:color_count * 3]
    palette_values = []
    for i in range(color_count):
        triplet = raw_palette[i * 3:i * 3 + 3]
        if len(triplet) == 3:
            palette_values.extend(triplet)
    palette_values.extend([0] * (768 - len(palette_values)))

    palette_img = Image.new("P", (1, 1))
    palette_img.putpalette(palette_values)
    quant = canvas.quantize(palette=palette_img, dither=Image.Dither.NONE)

    # Determine which palette entries actually occur on non-background pixels.
    qdata = list(quant.getdata())
    foreground_indices = set()
    for px, idx in zip(source_pixels, qdata):
        if not _is_background(px):
            foreground_indices.add(idx)

    pattern = pyembroidery.EmbPattern()
    pattern["name"] = "Matriz Magica"
    pattern["author"] = "Matriz Magica"
    sx = (width_mm * 10.0) / target_w
    sy = (height_mm * 10.0) / target_h
    row_step = max(1, int(round((row_spacing_mm * 10.0) / sy)))
    stitch_step = max(1, int(round((0.45 * 10.0) / sx)))

    canvas_pixels = canvas.load()
    quant_pixels = quant.load()
    for idx in sorted(foreground_indices):
        rgb = tuple(palette_values[idx * 3:idx * 3 + 3])
        stitches = []
        row_number = 0
        for y in range(0, target_h, row_step):
            runs = []
            x = 0
            while x < target_w:
                while x < target_w and (
                    _is_background(canvas_pixels[x, y]) or quant_pixels[x, y] != idx
                ):
                    x += 1
                start = x
                while x < target_w and (
                    not _is_background(canvas_pixels[x, y]) and quant_pixels[x, y] == idx
                ):
                    x += 1
                if x - start >= 2:
                    runs.append((start, x - 1))

            if row_number % 2:
                runs.reverse()
            for start, end in runs:
                xs = list(range(start, end + 1, stitch_step))
                if not xs or xs[-1] != end:
                    xs.append(end)
                if row_number % 2:
                    xs.reverse()
                first_x = xs[0]
                stitches.append((
                    int(round((ox + first_x) * sx)),
                    int(round((oy + y) * sy)),
                    pyembroidery.JUMP
                ))
                for xp in xs:
                    stitches.append((
                        int(round((ox + xp) * sx)),
                        int(round((oy + y) * sy)),
                        pyembroidery.STITCH
                    ))
            row_number += 1

        if stitches:
            color_hex = "#{:02X}{:02X}{:02X}".format(*rgb)
            pattern.add_block(stitches, color_hex)

    if not pattern.stitches:
        raise ValueError("Não foi possível gerar pontos. Tente uma ilustração com áreas coloridas.")
    pattern.move_center_to_origin()
    return pattern


@app.get("/health")
def health():
    return {"ok": True, "app": "Matriz Mágica", "engine": "pyembroidery", "version": "0.4.0"}


@app.post("/api/digitize")
async def digitize(
    image: UploadFile = File(...),
    width_cm: float = Form(8.0),
    height_cm: float = Form(8.0),
    colors: int = Form(6),
    row_spacing_mm: float = Form(0.45)
):
    if not image.content_type or not image.content_type.startswith("image/"):
        raise HTTPException(415, "Envie uma imagem PNG, JPG ou WEBP.")
    if not (1 <= width_cm <= MAX_CM and 1 <= height_cm <= MAX_CM):
        raise HTTPException(400, "Use dimensões entre 1 e 10 cm.")
    if not (2 <= colors <= 16):
        raise HTTPException(400, "Escolha de 2 a 16 cores.")
    if not (0.30 <= row_spacing_mm <= 0.80):
        raise HTTPException(400, "Espaçamento fora do intervalo permitido.")

    raw = await image.read()
    if len(raw) > 12 * 1024 * 1024:
        raise HTTPException(413, "Imagem muito grande. Limite: 12 MB.")
    try:
        img = Image.open(io.BytesIO(raw))
        if img.width * img.height > MAX_PIXELS:
            raise HTTPException(413, "A resolução da imagem é muito alta.")
        pattern = raster_to_pattern(img, width_cm, height_cm, colors, row_spacing_mm)
        out = io.BytesIO()
        pyembroidery.write_pes(pattern, out, {"explicit_trim": True})
        data = out.getvalue()
        if not data:
            raise ValueError("O gerador não retornou um arquivo.")
        return Response(
            content=data,
            media_type="application/octet-stream",
            headers={"Content-Disposition": 'attachment; filename="matriz-magica-brother-pe560l.pes"'}
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(422, f"Erro ao gerar PES: {str(exc)}")
