from collections import deque
import io
import math

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import Response, FileResponse
from PIL import Image, ImageFilter
import cv2
import numpy as np
import pyembroidery

app = FastAPI(title="Matriz Mágica - Engine PES", version="0.9.3")

MAX_CM = 10.0
MAX_PIXELS = 16_000_000
MAX_UPLOAD_BYTES = 12 * 1024 * 1024
MAX_STITCHES = 250_000
BACKGROUND_STEP_TOLERANCE = 24
MAX_STITCH_LENGTH_MM = 2.5
MIN_RUN_LENGTH_MM = 0.65


@app.get("/")
def home():
    return FileResponse("index.html")


def _find_border_background(img: Image.Image) -> bytearray:
    """Remove o fundo externo usando a cor de referência da borda.

    Compara cada pixel com a cor mediana da borda, e não com o pixel vizinho.
    Isso impede que um caminho de pixels antialiasados/gradientes faça o
    preenchimento 'vazar' progressivamente para dentro do desenho.
    Só pixels semelhantes e conectados às bordas são classificados como fundo.
    """
    width, height = img.size
    pixels = list(img.convert("RGB").getdata())

    border = []
    stride = max(1, (width + height) // 500)
    border.extend(pixels[x] for x in range(0, width, stride))
    border.extend(pixels[(height - 1) * width + x] for x in range(0, width, stride))
    border.extend(pixels[y * width] for y in range(0, height, stride))
    border.extend(pixels[y * width + width - 1] for y in range(0, height, stride))

    channels = list(zip(*border))
    reference = tuple(sorted(channel)[len(channel) // 2] for channel in channels)

    background = bytearray(width * height)
    queue = deque()
    tolerance_sq = 38 ** 2

    def is_background(index):
        r, g, b = pixels[index]
        dr, dg, db = r - reference[0], g - reference[1], b - reference[2]
        return dr * dr + dg * dg + db * db <= tolerance_sq

    def seed(index):
        if not background[index] and is_background(index):
            background[index] = 1
            queue.append(index)

    for x in range(width):
        seed(x)
        seed((height - 1) * width + x)
    for y in range(1, height - 1):
        seed(y * width)
        seed(y * width + width - 1)

    while queue:
        index = queue.popleft()
        x = index % width
        if x > 0:
            neighbor = index - 1
            if not background[neighbor] and is_background(neighbor):
                background[neighbor] = 1
                queue.append(neighbor)
        if x + 1 < width:
            neighbor = index + 1
            if not background[neighbor] and is_background(neighbor):
                background[neighbor] = 1
                queue.append(neighbor)
        if index >= width:
            neighbor = index - width
            if not background[neighbor] and is_background(neighbor):
                background[neighbor] = 1
                queue.append(neighbor)
        if index + width < width * height:
            neighbor = index + width
            if not background[neighbor] and is_background(neighbor):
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


def _runs_for_row(mask, y, width):
    """Retorna segmentos contínuos de pixels ativos numa linha 2D do OpenCV."""
    runs = []
    x = 0
    while x < width:
        while x < width and mask[y, x] == 0:
            x += 1
        start = x
        while x < width and mask[y, x] != 0:
            x += 1
        if x > start:
            runs.append((start, x - 1))
    return runs


def raster_to_pattern(
    img: Image.Image,
    width_cm: float,
    height_cm: float,
    color_count: int,
    row_spacing_mm: float
):
    """Gera PES por preenchimento raster horizontal com linhas alternadas.

    Esta é uma digitalização automática experimental. Não substitui
    digitalização profissional por objetos, satin, underlay ou compensação.
    """
    width_mm, height_mm = width_cm * 10.0, height_cm * 10.0
    target_w = max(80, min(400, int(width_mm * 4)))
    target_h = max(80, min(400, int(height_mm * 4)))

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
        pixel for pixel, is_bg in zip(source_pixels, background_mask) if not is_bg
    ]
    if len(foreground_pixels) < 10:
        raise ValueError("Não foi possível identificar áreas coloridas no desenho.")

    # Amostra limitada evita criar uma imagem temporária gigantesca.
    sample_pixels = foreground_pixels[::max(1, len(foreground_pixels) // 180000)]
    sample = Image.new("RGB", (len(sample_pixels), 1))
    sample.putdata(sample_pixels)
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

    for index, is_bg in enumerate(background_mask):
        if is_bg:
            continue
        x, y = index % target_w, index // target_w
        if quant_pixels[x, y] >= color_count:
            quant_pixels[x, y] = _nearest_palette_index(
                canvas_pixels[x, y], palette_values, color_count
            )

    # Segmenta cada cor em objetos conectados. Cada objeto recebe seu
    # próprio preenchimento e contorno; não tratamos a imagem como uma única
    # faixa raster contínua.
    pattern = pyembroidery.EmbPattern()
    pattern["name"] = "Matriz Magica"
    pattern["author"] = "Matriz Magica"

    sx = (width_mm * 10.0) / target_w
    sy = (height_mm * 10.0) / target_h
    row_step = max(1, int(round((row_spacing_mm * 10.0) / sy)))
    stitch_step = max(1, int(round((MAX_STITCH_LENGTH_MM * 10.0) / sx)))
    min_run_px = max(2, int(round(MIN_RUN_LENGTH_MM * 10.0 / sx)))
    contour_step_px = max(1, int(round(0.8 * 10.0 / min(sx, sy))))

    total_commands = 0
    min_component_area = max(12, int(round(0.10 * 10.0 / sx * 0.10 * 10.0 / sy)))
    components_by_color = {}

    # Converte os índices quantizados e o fundo uma única vez. A versão
    # anterior fazia um laço Python sobre todos os pixels para cada cor.
    quant_array = np.asarray(quant, dtype=np.uint8)
    foreground_array = (
        np.frombuffer(background_mask, dtype=np.uint8)
        .reshape((target_h, target_w)) == 0
    )

    for color_index in range(color_count):
        mask = (
            (quant_array == color_index) & foreground_array
        ).astype(np.uint8) * 255

        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        components = []
        for label in range(1, count):
            area = int(stats[label, cv2.CC_STAT_AREA])
            if area < min_component_area:
                continue

            # Recorta a região de interesse antes de extrair o contorno,
            # evitando comparar a imagem inteira para cada pequeno objeto.
            left = int(stats[label, cv2.CC_STAT_LEFT])
            top = int(stats[label, cv2.CC_STAT_TOP])
            box_w = int(stats[label, cv2.CC_STAT_WIDTH])
            box_h = int(stats[label, cv2.CC_STAT_HEIGHT])
            roi_labels = labels[top:top + box_h, left:left + box_w]
            roi_component = (roi_labels == label).astype(np.uint8) * 255
            contours, _ = cv2.findContours(
                roi_component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            if len(contours) == 0:
                continue

            local_contour = max(contours, key=cv2.contourArea).reshape(-1, 2)
            contour = local_contour + np.array([left, top], dtype=np.int32)
            component = np.zeros((target_h, target_w), dtype=np.uint8)
            component[top:top + box_h, left:left + box_w] = roi_component
            components.append((area, component, contour))
        if components:
            components_by_color[color_index] = components

    if len(components_by_color) == 0:
        raise ValueError("Não foi possível separar objetos para o bordado.")

    # Limite de segurança: imagens com ruído/antialias podem gerar centenas
    # de micro-regiões. Mantém as maiores para que a geração termine no plano
    # gratuito do servidor, em vez de ficar processando indefinidamente.
    ranked = sorted(
        (
            (area, color_index, component, contour)
            for color_index, items in components_by_color.items()
            for area, component, contour in items
        ),
        key=lambda item: item[0],
        reverse=True
    )[:160]
    components_by_color = {}
    for area, color_index, component, contour in ranked:
        components_by_color.setdefault(color_index, []).append(
            (area, component, contour)
        )

    # Uma única sequência/bloco por cor: cada objeto separado começa com
    # JUMP, mas não cria uma nova troca de linha. Isso mantém as trocas de
    # cor dentro do limite PES (máximo de 255) mesmo com muitos componentes.
    for color_index in sorted(
        components_by_color,
        key=lambda c: sum(item[0] for item in components_by_color[c]),
        reverse=True
    ):
        rgb = tuple(palette_values[color_index * 3:color_index * 3 + 3])
        color_stitches = []

        for area, component, contour in sorted(
            components_by_color[color_index], key=lambda item: item[0], reverse=True
        ):
            component_stitches = []

            # Estima a orientação dominante do objeto e gira sua máscara
            # para que as linhas de preenchimento acompanhem seu eixo maior.
            points = contour.astype(np.float32)
            if len(points) >= 5:
                ellipse = cv2.fitEllipse(points.reshape(-1, 1, 2))
                angle = float(ellipse[2])
                ellipse_width = float(ellipse[1][0])
                ellipse_height = float(ellipse[1][1])
                if ellipse_width < ellipse_height:
                    angle += 90.0
            else:
                angle = 0.0

            center = tuple(np.mean(points, axis=0).tolist())
            rotation = cv2.getRotationMatrix2D(center, angle, 1.0)
            rotated = cv2.warpAffine(
                component, rotation, (target_w, target_h),
                flags=cv2.INTER_NEAREST, borderValue=0
            )
            inverse_rotation = cv2.invertAffineTransform(rotation)

            row_number = 0
            for y in range(0, target_h, row_step):
                runs = _runs_for_row(rotated, y, target_w)
                reverse = (row_number % 2) == 1
                if reverse:
                    runs.reverse()
                for start_x, end_x in runs:
                    if end_x - start_x + 1 < min_run_px:
                        continue
                    if reverse:
                        xs = list(range(end_x, start_x, -stitch_step))
                        if not xs or xs[-1] != start_x:
                            xs.append(start_x)
                    else:
                        xs = list(range(start_x, end_x + 1, stitch_step))
                        if not xs or xs[-1] != end_x:
                            xs.append(end_x)

                    if not xs:
                        continue
                    rotated_points = np.array(
                        [[x, y, 1.0] for x in xs], dtype=np.float32
                    )
                    original_points = rotated_points @ inverse_rotation.T
                    valid_points = []
                    for px, py in original_points:
                        px_i = int(round(float(px)))
                        py_i = int(round(float(py)))
                        if 0 <= px_i < target_w and 0 <= py_i < target_h:
                            valid_points.append((px_i, py_i))
                    if len(valid_points) < 2:
                        continue

                    first_x, first_y = valid_points[0]
                    component_stitches.append((
                        int(round((ox + first_x) * sx)),
                        int(round((oy + first_y) * sy)),
                        pyembroidery.JUMP
                    ))
                    for stitch_x, stitch_y in valid_points:
                        component_stitches.append((
                            int(round((ox + stitch_x) * sx)),
                            int(round((oy + stitch_y) * sy)),
                            pyembroidery.STITCH
                        ))
                row_number += 1

            # Contorno independente para recuperar a leitura visual das formas.
            perimeter = contour[::contour_step_px]
            if len(perimeter) >= 3:
                first = perimeter[0]
                component_stitches.append((
                    int(round((ox + int(first[0])) * sx)),
                    int(round((oy + int(first[1])) * sy)),
                    pyembroidery.JUMP
                ))
                for point in perimeter[1:]:
                    component_stitches.append((
                        int(round((ox + int(point[0])) * sx)),
                        int(round((oy + int(point[1])) * sy)),
                        pyembroidery.STITCH
                    ))
                component_stitches.append((
                    int(round((ox + int(first[0])) * sx)),
                    int(round((oy + int(first[1])) * sy)),
                    pyembroidery.STITCH
                ))

            if component_stitches:
                color_stitches.extend(component_stitches)

        if color_stitches:
            total_commands += len(color_stitches)
            if total_commands > MAX_STITCHES:
                raise ValueError(
                    "A matriz ficou muito complexa. Reduza o tamanho ou as cores."
                )
            pattern.add_block(
                color_stitches,
                "#{:02X}{:02X}{:02X}".format(*rgb)
            )

    if len(pattern.stitches) == 0:
        raise ValueError("Não foi possível gerar pontos. Tente outra ilustração.")

    pattern.move_center_to_origin()
    return pattern


@app.get("/health")
def health():
    return {
        "ok": True,
        "app": "Matriz Mágica",
        "engine": "pyembroidery",
        "version": "0.9.3",
        "fill": "oriented-object-fill-with-contours"
    }


@app.post("/api/digitize")
async def digitize(
    image: UploadFile = File(...),
    width_cm: float = Form(10.0),
    height_cm: float = Form(10.0),
    colors: int = Form(7),
    row_spacing_mm: float = Form(0.40)
):
    if not image.content_type or not image.content_type.startswith("image/"):
        raise HTTPException(415, "Envie uma imagem PNG, JPG ou WEBP.")
    if not (1 <= width_cm <= MAX_CM and 1 <= height_cm <= MAX_CM):
        raise HTTPException(400, "Use dimensões entre 1 e 10 cm.")
    if not (2 <= colors <= 16):
        raise HTTPException(400, "Escolha de 2 a 16 cores.")
    if not (0.30 <= row_spacing_mm <= 0.70):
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
