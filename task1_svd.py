import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def main():
    project = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Сжатие изображения через SVD")
    parser.add_argument("image", nargs="?", type=Path,
                        default=project / "source-grayscale.png")
    args = parser.parse_args()

    with Image.open(args.image) as image:
        gray = image.convert("L")
    A = np.asarray(gray, dtype=np.float64)
    m, n = A.shape
    k_values = (1, 2, 4, 8, 16, 32, 64, 128, 256)
    if min(m, n) < max(k_values):
        parser.error("Высота и ширина изображения должны быть не меньше 256.")

    # Разложение вычисляется один раз для всех значений k.
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    norm_A = np.linalg.norm(A)

    # Размеры ячеек относятся только к рисунку для отчёта.
    width = 263
    height = round(width * m / n)
    gap = 16
    label_height = 30
    figure_width = 3 * width + 2 * gap
    figure_height = 3 * (height + label_height) + 2 * gap
    figure = Image.new("L", (figure_width, figure_height), 255)
    draw = ImageDraw.Draw(figure)
    try:
        font = ImageFont.truetype("LiberationSerif-Regular.ttf", 24)
    except OSError:
        font = ImageFont.load_default(size=24)

    rows = []
    for index, k in enumerate(k_values):
        # Каждый выбранный столбец U умножается на своё число из s.
        A_k = (U[:, :k] * s[:k]) @ Vt[:k, :]

        stored = k * (m + n + 1)
        share = 100 * stored / (m * n)
        error = 100 * np.linalg.norm(A - A_k) / norm_A if norm_A else 0.0
        rows.append((k, stored, f"{share:.8f}", f"{error:.8f}"))

        # Яркости ограничиваются и округляются только для показа.
        pixels = np.rint(np.clip(A_k, 0, 255)).astype(np.uint8)
        preview = Image.fromarray(pixels)
        preview = preview.resize((width, height), Image.Resampling.LANCZOS)
        row, col = divmod(index, 3)
        x = col * (width + gap)
        y = row * (height + label_height + gap)
        draw.text((x + width / 2, y + 12), f"k = {k}",
                  fill=0, font=font, anchor="mm")
        figure.paste(preview, (x, y + label_height))

    output = project / "task1-output"
    output.mkdir(exist_ok=True)
    figure.save(output / "svd-reconstructions.png", optimize=True)
    with (output / "metrics.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("k", "stored_values", "stored_percent", "error_percent"))
        writer.writerows(rows)


if __name__ == "__main__":
    main()
