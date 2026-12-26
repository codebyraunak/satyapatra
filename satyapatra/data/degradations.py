"""Realistic document scan degradations for Track 3 robustness & abstention testing."""

from __future__ import annotations

import io
import math
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def pil_to_bgr(img: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2BGR)


def bgr_to_pil(arr: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB))


def apply_rotation_skew(img: Image.Image, angle_deg: float) -> Image.Image:
    """Rotate document scan slightly on a light-paper background."""
    return img.rotate(angle_deg, resample=Image.BICUBIC, expand=True, fillcolor=(242, 240, 236))


def apply_gaussian_blur(img: Image.Image, radius: float = 1.6) -> Image.Image:
    return img.filter(ImageFilter.GaussianBlur(radius=radius))


def apply_motion_blur(img: Image.Image, kernel_size: int = 9, angle_deg: float = 15.0) -> Image.Image:
    bgr = pil_to_bgr(img)
    k = np.zeros((kernel_size, kernel_size), dtype=np.float32)
    k[kernel_size // 2, :] = np.ones(kernel_size, dtype=np.float32)
    rot = cv2.getRotationMatrix2D((kernel_size / 2 - 0.5, kernel_size / 2 - 0.5), angle_deg, 1.0)
    k = cv2.warpAffine(k, rot, (kernel_size, kernel_size))
    k /= max(k.sum(), 1e-6)
    blurred = cv2.filter2D(bgr, -1, k)
    return bgr_to_pil(blurred)


def apply_uneven_shadow(img: Image.Image, strength: float = 0.45, seed: int = 0) -> Image.Image:
    """Simulate a phone-camera hand/ambient lighting gradient across the page."""
    rng = np.random.default_rng(seed)
    arr = np.array(img.convert("RGB"), dtype=np.float32)
    h, w, _ = arr.shape
    y = np.linspace(0, 1, h)[:, None]
    x = np.linspace(0, 1, w)[None, :]
    cx, cy = rng.uniform(0.2, 0.8), rng.uniform(0.2, 0.8)
    dist = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
    mask = 1.0 - strength * np.clip(dist / 1.1, 0.0, 1.0)
    arr = np.clip(arr * mask[:, :, None], 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def apply_low_dpi_and_jpeg(img: Image.Image, scale: float = 0.5, quality: int = 32) -> Image.Image:
    """Downscale and re-upscale with heavy JPEG compression (WhatsApp/scan forwarding effect)."""
    w, h = img.size
    small = img.resize((max(64, int(w * scale)), max(64, int(h * scale))), Image.BILINEAR)
    buf = io.BytesIO()
    small.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    compressed = Image.open(buf).convert("RGB")
    return compressed.resize((w, h), Image.BILINEAR)


def apply_sensor_noise(img: Image.Image, sigma: float = 12.0, seed: int = 0) -> Image.Image:
    rng = np.random.default_rng(seed)
    arr = np.array(img.convert("RGB"), dtype=np.float32)
    noise = rng.normal(0.0, sigma, arr.shape)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def apply_ink_stamp(
    img: Image.Image,
    text: str = "RECEIVED",
    center_rel: Tuple[float, float] = (0.72, 0.68),
    color: Tuple[int, int, int, int] = (170, 35, 45, 110),
) -> Image.Image:
    """Overlay a semi-transparent tilted rubber office stamp."""
    base = img.convert("RGBA")
    w, h = base.size
    stamp = Image.new("RGBA", (320, 110), (0, 0, 0, 0))
    d = ImageDraw.Draw(stamp)
    d.rectangle([6, 6, 314, 104], outline=color, width=5)
    d.rectangle([14, 14, 306, 96], outline=color, width=2)
    d.text((62, 42), text, fill=color)
    stamp = stamp.rotate(18, expand=True, resample=Image.BICUBIC)
    px = int(w * center_rel[0] - stamp.width / 2)
    py = int(h * center_rel[1] - stamp.height / 2)
    base.alpha_composite(stamp, dest=(max(0, px), max(0, py)))
    return base.convert("RGB")


def apply_region_occlusion(
    img: Image.Image,
    bbox: Tuple[int, int, int, int],
    mode: str = "smudge",
    seed: int = 0,
) -> Image.Image:
    """Make a specific field bounding box genuinely unreadable (smudge, heavy blur, or ink blot)."""
    out = img.copy().convert("RGB")
    x1, y1, x2, y2 = bbox
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(out.width, x2), min(out.height, y2)
    if x2 <= x1 or y2 <= y1:
        return out
    if mode == "heavy_blur":
        crop = out.crop((x1, y1, x2, y2)).filter(ImageFilter.GaussianBlur(radius=12.0))
        out.paste(crop, (x1, y1))
    elif mode == "ink_blot":
        d = ImageDraw.Draw(out)
        d.rectangle([x1 - 2, y1 - 2, x2 + 2, y2 + 2], fill=(28, 28, 32))
    else:  # realistic smudge + overexposure washout
        rng = np.random.default_rng(seed)
        crop = out.crop((x1, y1, x2, y2)).filter(ImageFilter.GaussianBlur(radius=9.0))
        arr = np.array(crop, dtype=np.float32)
        arr = arr * 0.35 + 165.0 + rng.normal(0, 14.0, arr.shape)
        out.paste(Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)), (x1, y1))
    return out


def degrade_mobile_scan(
    img: Image.Image,
    severity: str = "moderate",
    seed: int = 42,
) -> Tuple[Image.Image, List[str]]:
    """Apply a realistic phone-camera / office-scanner degradation bundle."""
    rng = np.random.default_rng(seed)
    applied: List[str] = []
    out = img.convert("RGB")

    if severity == "mild":
        angle = float(rng.uniform(-2.8, 2.8))
        out = apply_rotation_skew(out, angle)
        out = apply_uneven_shadow(out, strength=0.25, seed=seed)
        out = apply_sensor_noise(out, sigma=5.0, seed=seed)
        applied.extend([f"skew({angle:.1f}deg)", "shadow(0.25)", "noise(5)"])
    elif severity == "moderate":
        angle = float(rng.uniform(-5.5, 5.5))
        if abs(angle) < 1.8:
            angle = math.copysign(3.2, angle or 1.0)
        out = apply_rotation_skew(out, angle)
        out = apply_uneven_shadow(out, strength=0.45, seed=seed)
        out = apply_gaussian_blur(out, radius=1.2)
        out = apply_low_dpi_and_jpeg(out, scale=0.65, quality=38)
        out = apply_sensor_noise(out, sigma=8.0, seed=seed)
        out = apply_ink_stamp(out, text="PAID / VERIFIED", center_rel=(0.76, 0.72))
        applied.extend(
            [f"skew({angle:.1f}deg)", "shadow(0.45)", "blur(1.2)", "jpeg(38)", "noise(8)", "stamp"]
        )
    else:  # extreme / barely-legible
        angle = float(rng.uniform(-7.0, 7.0))
        out = apply_rotation_skew(out, angle)
        out = apply_uneven_shadow(out, strength=0.62, seed=seed)
        out = apply_motion_blur(out, kernel_size=13, angle_deg=float(rng.uniform(-20, 20)))
        out = apply_low_dpi_and_jpeg(out, scale=0.32, quality=16)
        out = apply_sensor_noise(out, sigma=18.0, seed=seed)
        applied.extend(
            [f"skew({angle:.1f}deg)", "shadow(0.62)", "motion_blur(13)", "jpeg(16)", "noise(18)"]
        )

    return out, applied
