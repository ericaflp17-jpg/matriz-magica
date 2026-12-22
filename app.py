from collections import deque
import io

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import Response, FileResponse
from PIL import Image, ImageFilter
import pyembroidery

app = FastAPI(title="Matriz Mágica - Engine PES", version="0.5.0")

MAX_CM = 10.0
MAX_PIXELS = 16_000_000
BACKGROUND_STEP_TOLERANCE = 22


@app.get("/")
def home():
    return FileResponse("index.html")


def _find_border_background(img: Image.Image) -> bytearray:
    """Mark only pixels connected to the image border through smooth color changes.

    This removes continuous outer backgrounds (including soft gradients) while
    retaining enclosed white details such as foam, bubbles and highlights.
    """
    width, height = img.size
    pixels = list(img.getdata())
    background = bytearray(width * height)
    queue = deque()

    def add_seed(index):
        if not background[index]:
            background[index] = 1
            queue.append(index)

    for x in range(width):
        add_seed(x)
        add_seed((height - 1) * width + x)
    for y in range(1, height - 1):
        add_seed(y * width)
        add_seed(y * width + width - 1)

    tolerance_sq = BACKGROUND_STEP_TOLERANCE ** 2
    while queue:
        index = queue.popleft()
        x = index % width
        current = pixels[index]
        neighbors = []
        if x > 0:
            neighbors.append(index - 1)
        if x + 1 < width:
            neighbors.append(index + 1)
        if index >= width:
            neighbors.append(index - width)
        if index + width < width * height:
            neighbors.append(index + width)

        for neighbor in neighbors:
            if background[neighbor]:
                continue
            candidate = pixels[neighbor]
            dr = current[0] - candidate[0]
            dg = current[1] - candidate[1]
            db = current[2] - candidate[2]
            if dr * dr + dg * dg + db * db <= tolerance_sq:
                background[neighbor] = 1
                queue.append(neighbor)

    return background


def raster_to_pattern(img: Image.Image, width_cm: float, height_cm: float, color_count: int, row_spacing_mm: float):
    """Create a color-separated raster-fill PES pattern (experimental digitizer)."""
    width_mm, height_mm = width_cm * 10.0, height_cm * 10.0

    # Five pixels per millimeter gives finer source sampling than the previous
    # three-pixel grid while keeping the embroidery canvas within safe limits.
    target_w = max(40, min(600, int(width_mm * 5)))
    target_h = max(40, min(600, int(height_mm * 5)))

    rgba = img.convert("RGBA")
    white = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    white.alpha_composite(rgba)
    rgb_img = white.convert("RGB")
    rgb_img.thumbnail((target_w, target_h), Image.Resampling.LANCZOS)

    canvas = Image.new("RGB", (target_w, target_h), (255, 255, 255))
    ox = (target_w - rgb_img.width) // 2
    oy = (target_h - rgb_img.height) // 2
    canvas.paste(rgb_img, (ox, oy))

    # Remove the border-connected background, not every white/near-white pixel.
    # This preserves white foam, bubbles and highlights inside the illustration.
    background_mask = _find_border_background(canvas)
    source_pixels = list(canvas.getdata())
    foreground_pixels = [
        pixel for pixel, is_background in zip(source_pixels, background_mask)
        if not is_background
    ]
    if not foreground_pixels:
        raise ValueError("Não foi possível identificar áreas coloridas no desenho.")

    # Build the thread palette only from the illustration itself.
    sample = Image.new("RGB", (len(foreground_pixels), 1))
    sample.putdata(foreground_pixels)
    sample_quant = sample.quantize(colors=color_count, method=Image.Quantize.MEDIANCUT)
    raw_palette = sample_quant.getpalette()
    palette_values = raw_palette[:color_count * 3]
    palette_values.extend([0] * (768 - len(palette_values)))

    palette_img = Image.new("P", (1, 1))
    palette_img.putpalette(palette_values)
    quant = canvas.quantize(palette=palette_img, dither=Image.Dither.NONE)

    # Smooth isolated color noise without converting palette indices to RGB.
    quant = quant.filter(ImageFilter.ModeFilter(3))
    quant_pixels = quant.load()
    canvas_pixels = canvas.load()

    # Mode filtering can pull the background palette index one pixel inward
    # along an edge. Reassign any such label to the nearest real thread color.
    for index, is_background in enumerate(background_mask):
        if is_background:
            continue
        x = index % target_w
        y = index // target_w
        if quant_pixels[x, y] >= color_count:
            red, green, blue = canvas_pixels[x, y]
            nearest = min(
                range(color_count),
                key=lambda palette_index: (
                    (red - palette_values[palette_index * 3]) ** 2
                    + (green - palette_values[palette_index * 3 + 1]) ** 2
                    + (blue - palette_values[palette_index * 3 + 2]) ** 2
                )
            )
            quant_pixels[x, y] = nearest

    foreground_indices = set()
    for index, is_background in enumerate(background_mask):
        if not is_background:
            foreground_indices.add(quant_pixels[index % target_w, index // target_w])

    pattern = pyembroidery.EmbPattern()
    pattern["name"] = "Matriz Magica"
    pattern["author"] = "Matriz Magica"

    sx = (width_mm * 10.0) / target_w
    sy = (height_mm * 10.0) / target_h
    row_step = max(1, int(round((row_spacing_mm * 10.0) / sy)))
    stitch_step = max(1, int(round((0.45 * 10.0) / sx)))

    for color_index in sorted(foreground_indices):
        rgb = tuple(palette_values[color_index * 3:color_index * 3 + 3])
        stitches = []

        for row_number, y in enumerate(range(0, target_h, row_step)):
            runs = []
            x = 0
            while x < target_w:
                while x < target_w and (
                    background_mask[y * target_w + x]
                    or quant_pixels[x, y] != color_index
                ):
                    x += 1
                start = x
                while x < target_w and (
                    not background_mask[y * target_w + x]
                    and quant_pixels[x, y] == color_index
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

                stitches.append((
                    int(round((ox + xs[0]) * sx)),
                    int(round((oy + y) * sy)),
                    pyembroidery.JUMP
                ))
                for stitch_x in xs:
                    stitches.append((
                        int(round((ox + stitch_x) * sx)),
                        int(round((oy + y) * sy)),
                        pyembroidery.STITCH
                    ))

        if stitches:
            color_hex = "#{:02X}{:02X}{:02X}".format(*rgb)
            pattern.add_block(stitches, color_hex)

    if not pattern.stitches:
        raise ValueError("Não foi possível gerar pontos. Tente uma ilustração com áreas coloridas.")

    pattern.move_center_to_origin()
    return pattern


@app.get("/health")
def health():
    return {
        "ok": True,
        "app": "Matriz Mágica",
        "engine": "pyembroidery",
        "version": "0.5.0"
    }


@app.post("/api/digitize")
async def digitize(
    image: UploadFile = File(...),
    width_cm: float = Form(8.0),
    height_cm: float = Form(8.0),
    colors: int = Form(8),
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
