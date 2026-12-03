from __future__ import annotations

import io
import os
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont
from vtf.core.rng import make_np_rng, make_rng
from vtf.core.schema import DifficultyVector

BASE_WIDTH = 1024
BASE_HEIGHT = 768

FONT_REGULAR_PATH = "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf"
FONT_BOLD_PATH = "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf"

PALETTE = {
    "bg": "#0C0E15",
    "panel": "#131622",
    "grid": "#262D42",
    "text": "#F5F7FA",
    "muted": "#9CA3AF",
    "violet": "#8B5CF6",
    "cyan": "#06B6D4",
    "indigo": "#6366F1",
    "emerald": "#10B981",
    "amber": "#F59E0B",
    "rose": "#F43F5E",
}


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    path = FONT_BOLD_PATH if bold else FONT_REGULAR_PATH
    if os.path.exists(path):
        return ImageFont.truetype(path, max(8, int(round(size))))
    return ImageFont.load_default()


def canvas_dimensions(difficulty: DifficultyVector) -> tuple[int, int]:
    w = max(256, int(round(BASE_WIDTH * difficulty.resolution_scale)))
    h = max(192, int(round(BASE_HEIGHT * difficulty.resolution_scale)))
    return w, h


def create_canvas(difficulty: DifficultyVector) -> tuple[Image.Image, ImageDraw.ImageDraw, int, int]:
    w, h = canvas_dimensions(difficulty)
    img = Image.new("RGB", (w, h), PALETTE["bg"])
    draw = ImageDraw.Draw(img)
    return img, draw, w, h


def draw_clutter_layer(
    draw: ImageDraw.ImageDraw,
    w: int,
    h: int,
    seed: int,
    difficulty: DifficultyVector,
    margin_top: int = 84,
) -> None:
    """Draw deterministic peripheral calibration marks scaled by difficulty.clutter."""
    if difficulty.clutter <= 0.01 and difficulty.distractor_count == 0:
        return
    rng = make_rng(seed, "clutter")
    tick_count = int(round(difficulty.clutter * 45)) + difficulty.distractor_count * 2
    for _ in range(tick_count):
        x = rng.randint(24, max(25, w - 24))
        y = rng.randint(margin_top, max(margin_top + 1, h - 24))
        length = rng.randint(4, 10)
        draw.line([(x - length, y), (x + length, y)], fill="#1E2436", width=1)
        draw.line([(x, y - length), (x, y + length)], fill="#1E2436", width=1)


def apply_post_effects(
    img: Image.Image,
    seed: int,
    difficulty: DifficultyVector,
) -> Image.Image:
    """Apply deterministic blur, contrast, Gaussian noise, and JPEG compression artifacts."""
    out = img

    if difficulty.blur_sigma > 0.01:
        out = out.filter(ImageFilter.GaussianBlur(radius=float(difficulty.blur_sigma)))

    if abs(difficulty.contrast_ratio - 1.0) > 0.01:
        out = ImageEnhance.Contrast(out).enhance(float(difficulty.contrast_ratio))

    if difficulty.noise_sigma > 0.01:
        np_rng = make_np_rng(seed, "pixel_noise")
        arr = np.asarray(out, dtype=np.float32)
        noise = np_rng.standard_normal(size=arr.shape, dtype=np.float32) * np.float32(difficulty.noise_sigma)
        arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
        out = Image.fromarray(arr, mode="RGB")

    if difficulty.jpeg_quality < 100:
        jbuf = io.BytesIO()
        out.save(jbuf, format="JPEG", quality=int(difficulty.jpeg_quality), subsampling=0)
        jbuf.seek(0)
        out = Image.open(jbuf).convert("RGB")

    return out


def encode_deterministic_png(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG", compress_level=1, optimize=False)
    return buf.getvalue()
