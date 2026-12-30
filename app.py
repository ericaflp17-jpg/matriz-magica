import base64
import io

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse
from PIL import Image
import pyembroidery

import engine

VERSION = "1.1.0"
app = FastAPI(title="Matriz Mágica - Engine PES", version=VERSION)
MAX_PIXELS = 16_000_000
MAX_UPLOAD_BYTES = 12 * 1024 * 1024


@app.get("/")
def home():
    return FileResponse("index.html")


@app.get("/health")
def health():
    return {"ok": True, "app": "Matriz Mágica", "version": VERSION}


@app.post("/api/digitize")
def digitize(
    image: UploadFile = File(...),
    width_cm: float = Form(10.0),
    height_cm: float = Form(10.0),
    colors: int = Form(7),
    row_spacing_mm: float = Form(0.40),
    outline: bool = Form(True),
):
    if not (1 <= width_cm <= 10 and 1 <= height_cm <= 10):
        raise HTTPException(400, "Use dimensões entre 1 e 10 cm.")
    if not 2 <= colors <= 16:
        raise HTTPException(400, "Escolha de 2 a 16 cores.")
    if not 0.30 <= row_spacing_mm <= 0.70:
        raise HTTPException(400, "Espaçamento fora do intervalo permitido.")
    raw = image.file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Imagem muito grande. Limite: 12 MB.")
    try:
        img = Image.open(io.BytesIO(raw))
        if img.width * img.height > MAX_PIXELS:
            raise HTTPException(413, "A resolução da imagem é muito alta.")
        pattern = engine.digitize(img, width_cm, height_cm, colors, row_spacing_mm, outline)
        out = io.BytesIO()
        pyembroidery.write_pes(pattern, out)
        return {
            "pes": base64.b64encode(out.getvalue()).decode(),
            "preview": base64.b64encode(engine.render(pattern)).decode(),
            **engine.summary(pattern),
        }
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    except Exception:
        raise HTTPException(422, "Não consegui processar essa imagem. Tente outra.")
