from collections import deque
import io
import math

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import Response, FileResponse
from PIL import Image, ImageFilter
import pyembroidery

app = FastAPI(title="Matriz Mágica - Engine PES", version="0.6.0")

MAX_CM = 10.0
MAX_PIXELS = 16_000_000
MAX_UPLOAD_BYTES = 12 * 1024 * 1024
MAX_STITCHES = 250_000
BACKGROUND_STEP_TOLERANCE = 22
DEFAULT_STITCH_LENGTH_MM = 0.45


@app.get("/")
def home():
    return FileResponse("index.html")


def _find_border_background(img: Image.Image) -> bytearray:
    """Remove only background regions connected to the image border."""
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
        if x > 0:
            neighbors = (index - 1, index - width if index >= width else -1,
                         index + width if index + width < width * height else -1)
        else:
            neighbors = (index - width if index >= width else -1,
                         index + width if index + width < width * height else -1)
        if x + 1 < width:
            neighbors += (index + 1,)

        for neighbor in neighbors:
            if neighbor < 0 or background[neighbor]:
                continue
            candidate = pixels[neighbor]
            dr = current[0] - candidate[0]
            dg = current[1] - candidate[1]
            db = current[2] - candidate[2]
            if dr * dr + dg * dg + db * db <= tolerance_sq:
                background[neighbor] = 1
                queue.append(neighbor)

    return background


def _nearest_palette_index(rgb, palette_values, color_count):
    red, green, blue = rgb
    return min(
        range(color_count),
        key=lambda i: (
            (red - palette_values[i * 3]) ** 2
            + (green - palette_values[i * 3 + 1]) ** 2
            + (blue - palette_values[i * 3 + 2]) ** 2
        )
    )


def raster_to_pattern(
    img: Image.Image,
    width_cm: float,
    height_cm: float,
    color_count: int,
    row_spacing_mm: float
):
    """Create an experimental PES pattern using diagonal fill scanlines.

    This improves the stitch direction over the former horizontal raster fill,
    but it is not a replacement for professional object-based digitizing.
    """
    width_mm, height_mm = width_cm * 10.0, height_cm * 10.0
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

    background_mask = _find_border_background(canvas)
    source_pixels = list(canvas.getdata())
    foreground_pixels = [
        pixel for pixel, is_background in zip(source_pixels, background_mask)
        if not is_background
    ]
    if not foreground_pixels:
        raise ValueError("Não foi possível identificar áreas coloridas no desenho.")

    sample = Image.new("RGB", (len(foreground_pixels), 1))
    sample.putdata(foreground_pixels)
    sample_quant = sample.quantize(
        colors=color_count,
        method=Image.Quantize.MEDIANCUT
    )
    raw_palette = sample_quant.getpalette()
    palette_values = raw_palette[:color_count * 3]
    palette_values.extend([0] * (768 - len(palette_values)))

    palette_img = Image.new("P", (1, 1))
    palette_img.putpalette(palette_values)
    quant = canvas.quantize(palette=palette_img, dither=Image.Dither.NONE)
    quant = quant.filter(ImageFilter.ModeFilter(3))
    quant_pixels = quant.load()
    canvas_pixels = canvas.load()

    for index, is_background in enumerate(background_mask):
        if is_background:
            continue
        x, y = index % target_w, index // target_w
        if quant_pixels[x, y] >= color_count:
            quant_pixels[x, y] = _nearest_palette_index(
                canvas_pixels[x, y], palette_values, color_count
            )

    foreground_indices = {
        quant_pixels[index % target_w, index // target_w]
        for index, is_background in enumerate(background_mask)
        if not is_background
    }

    pattern = pyembroidery.EmbPattern()
    pattern["name"] = "Matriz Magica"
    pattern["author"] = "Matriz Magica"

    # Coordinates are in tenths of a millimeter, as expected by pyembroidery.
    sx = (width_mm * 10.0) / target_w
    sy = (height_mm * 10.0) / target_h
    diagonal_pixel_mm10 = math.hypot(sx, sy)
    stitch_step_px = max(
        1, int(round((DEFAULT_STITCH_LENGTH_MM * 10.0) / diagonal_pixel_mm10))
    )
    average_pixel_mm10 = (sx + sy) / 2.0
    diagonal_row_step = max(
        1,
        int(round((row_spacing_mm * 10.0 * math.sqrt(2)) / average_pixel_mm10))
    )

    stitch_total = 0
    for color_index in sorted(foreground_indices):
        rgb = tuple(palette_values[color_index * 3:color_index * 3 + 3])
        stitches = []
        line_number = 0

        # Each diagonal is y - x = offset. Alternating direction creates a
        # more continuous fill texture and avoids the old horizontal banding.
        for offset in range(-(target_w - 1), target_h, diagonal_row_step):
            x_start = max(0, -offset)
            x_end = min(target_w - 1, target_h - 1 - offset)
            if x_start > x_end:
                continue

            runs = []
            x = x_start
            while x <= x_end:
                y = x + offset
                while x <= x_end and (
                    background_mask[y * target_w + x]
                    or quant_pixels[x, y] != color_index
                ):
                    x += 1
                    y = x + offset

                run_start = x
                while x <= x_end:
                    y = x + offset
                    if background_mask[y * target_w + x] or quant_pixels[x, y] != color_index:
                        break
                    x += 1

                run_end = x - 1
                if run_end - run_start >= 1:
                    runs.append((run_start, run_end))

            reverse_line = (line_number % 2) == 1
            if reverse_line:
                runs.reverse()

            for run_start, run_end in runs:
                if reverse_line:
                    xs = list(range(run_end, run_start - 1, -stitch_step_px))
                    if not xs or xs[-1] != run_start:
                        xs.append(run_start)
                else:
                    xs = list(range(run_start, run_end + 1, stitch_step_px))
                    if not xs or xs[-1] != run_end:
                        xs.append(run_end)

                first_x = xs[0]
                first_y = first_x + offset
                stitches.append((
                    int(round((ox + first_x) * sx)),
                    int(round((oy + first_y) * sy)),
                    pyembroidery.JUMP
                ))
                for stitch_x in xs:
                    stitch_y = stitch_x + offset
                    stitches.append((
                        int(round((ox + stitch_x) * sx)),
                        int(round((oy + stitch_y) * sy)),
                        pyembroidery.STITCH
                    ))

            line_number += 1

        if stitches:
            stitch_total += len(stitches)
            if stitch_total > MAX_STITCHES:
                raise ValueError(
                    "O desenho gerou pontos demais. Reduza o tamanho ou use menos detalhes."
                )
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
        "version": "0.6.0",
        "fill": "diagonal-raster-experimental"
    }


@app.post("/api/digitize")
async def digitize(
    image: UploadFile = File(...),
    width_cm: float = Form(10.0),
    height_cm: float = Form(10.0),
    colors: int = Form(10),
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
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Imagem muito grande. Limite: 12 MB.")

    try:
        img = Image.open(io.BytesIO(raw)).convert("RGBA")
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
            headers={
                "Content-Disposition":
                    'attachment; filename="matriz-magica-brother-pe560l.pes"'
            }
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(422, f"Erro ao gerar PES: {str(exc)}")
