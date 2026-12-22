from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import Response, FileResponse
from PIL import Image
import io
import pyembroidery

app = FastAPI(title="Matriz Mágica - Engine PES", version="0.3.0")

@app.get("/")
def home():
    return FileResponse("index.html")

MAX_CM = 10.0
MAX_PIXELS = 16_000_000

def raster_to_pattern(img: Image.Image, width_cm: float, height_cm: float, color_count: int, row_spacing_mm: float):
    width_mm, height_mm = width_cm * 10.0, height_cm * 10.0
    target_w = max(20, min(600, int(width_mm * 3)))
    target_h = max(20, min(600, int(height_mm * 3)))
    img = img.convert("RGBA")
    background = Image.new("RGBA", img.size, "white")
    background.alpha_composite(img)
    img = background.convert("RGB")
    img.thumbnail((target_w, target_h), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (target_w, target_h), "white")
    ox, oy = (target_w - img.width) // 2, (target_h - img.height) // 2
    canvas.paste(img, (ox, oy))

    quant = canvas.quantize(colors=color_count, method=Image.Quantize.MEDIANCUT)
    palette = quant.getpalette()
    used = sorted(set(quant.getdata()))
    pattern = pyembroidery.EmbPattern()
    pattern["name"] = "Matriz Magica"
    sx = (width_mm * 10.0) / target_w
    sy = (height_mm * 10.0) / target_h
    row_step = max(1, int(round((row_spacing_mm * 10.0) / sy)))
    stitch_step = max(1, int(round((0.45 * 10.0) / sx)))

    for idx in used:
        rgb = tuple(palette[idx * 3:idx * 3 + 3])
        if min(rgb) > 242 and max(rgb) > 247:
            continue
        stitches = []
        row_no = 0
        for y in range(0, target_h, row_step):
            runs = []
            x = 0
            while x < target_w:
                while x < target_w and quant.getpixel((x, y)) != idx:
                    x += 1
                start = x
                while x < target_w and quant.getpixel((x, y)) == idx:
                    x += 1
                if x - start >= 2:
                    runs.append((start, x - 1))
            if row_no % 2:
                runs.reverse()
            for start, end in runs:
                xs = list(range(start, end + 1, stitch_step))
                if not xs or xs[-1] != end:
                    xs.append(end)
                if row_no % 2:
                    xs.reverse()
                first_x = xs[0]
                stitches.append((int(round((ox + first_x) * sx)), int(round((oy + y) * sy)), pyembroidery.JUMP))
                for xp in xs:
                    stitches.append((int(round((ox + xp) * sx)), int(round((oy + y) * sy)), pyembroidery.STITCH))
            row_no += 1
        if stitches:
            pattern.add_block(stitches, "#{:02X}{:02X}{:02X}".format(*rgb))

    if not pattern.stitches:
        raise ValueError("Não foi possível gerar pontos. Tente uma ilustração com áreas coloridas.")
    pattern.move_center_to_origin()
    return pattern

@app.get("/health")
def health():
    return {"ok": True, "app": "Matriz Mágica", "engine": "pyembroidery"}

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
