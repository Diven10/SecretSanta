"""Vectorized NumPy RGBA alpha-blending & crisp Pillow UI rendering helpers."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

import config


def load_rgba_bgra(path: Path) -> np.ndarray:
    """Load an RGBA PNG into a NumPy BGRA uint8 array."""
    pil = Image.open(path).convert("RGBA")
    rgba = np.array(pil, dtype=np.uint8)
    return cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA)


def overlay_bgra(
    dst_bgr: np.ndarray,
    src_bgra: np.ndarray,
    center_x: float,
    center_y: float,
    scale: float = 1.0,
    angle_deg: float = 0.0,
    opacity: float = 1.0,
) -> None:
    """Alpha-blend a BGRA sprite centered at (center_x, center_y) with clipping."""
    if opacity <= 0.01 or scale <= 0.02:
        return

    src = src_bgra
    if abs(scale - 1.0) > 0.01:
        nw = max(2, int(src.shape[1] * scale))
        nh = max(2, int(src.shape[0] * scale))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        src = cv2.resize(src, (nw, nh), interpolation=interp)

    if abs(angle_deg) > 0.35:
        h, w = src.shape[:2]
        rad = np.deg2rad(abs(angle_deg))
        nw = int(w * np.cos(rad) + h * np.sin(rad)) + 2
        nh = int(h * np.cos(rad) + w * np.sin(rad)) + 2
        m = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), -angle_deg, 1.0)
        m[0, 2] += (nw - w) * 0.5
        m[1, 2] += (nh - h) * 0.5
        src = cv2.warpAffine(
            src,
            m,
            (nw, nh),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0, 0),
        )

    sh, sw = src.shape[:2]
    dh, dw = dst_bgr.shape[:2]

    x0 = int(round(center_x - sw * 0.5))
    y0 = int(round(center_y - sh * 0.5))
    x1 = x0 + sw
    y1 = y0 + sh

    # Safe boundary clipping
    cx0 = max(0, x0)
    cy0 = max(0, y0)
    cx1 = min(dw, x1)
    cy1 = min(dh, y1)
    if cx0 >= cx1 or cy0 >= cy1:
        return

    sx0 = cx0 - x0
    sy0 = cy0 - y0
    sx1 = sx0 + (cx1 - cx0)
    sy1 = sy0 + (cy1 - cy0)

    roi_src = src[sy0:sy1, sx0:sx1]
    roi_dst = dst_bgr[cy0:cy1, cx0:cx1]

    alpha = (roi_src[:, :, 3:4].astype(np.float32) / 255.0) * float(opacity)
    blended = roi_src[:, :, :3].astype(np.float32) * alpha + roi_dst.astype(np.float32) * (1.0 - alpha)
    dst_bgr[cy0:cy1, cx0:cx1] = np.clip(blended, 0, 255).astype(np.uint8)


@lru_cache(maxsize=32)
def get_font(size: int, bold: bool = True) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a crisp system font on macOS/Linux/Windows with safe fallback."""
    candidates = [
        "/System/Library/Fonts/Supplemental/Avenir Next.ttc",
        "/System/Library/Fonts/SFNSRounded.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def _pil_to_bgra(img: Image.Image) -> np.ndarray:
    rgba = np.array(img.convert("RGBA"), dtype=np.uint8)
    return cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA)


@lru_cache(maxsize=64)
def make_pill_sprite(
    text: str,
    width: int,
    height: int,
    bg_rgba: tuple[int, int, int, int],
    border_rgba: tuple[int, int, int, int],
    text_rgb: tuple[int, int, int] = (255, 250, 240),
    font_size: int = 24,
    glow: bool = False,
) -> np.ndarray:
    """Create a sleek, minimal frosted pill sprite without heavy neon outlines."""
    pad = 10
    cw, ch = width + pad * 2, height + pad * 2
    img = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))

    # Subtle ambient drop shadow instead of neon glow
    sh = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    ImageDraw.Draw(sh).rounded_rectangle(
        (pad, pad + 3, pad + width, pad + height + 3),
        radius=height // 2,
        fill=(0, 0, 0, 72),
    )
    sh = sh.filter(ImageFilter.GaussianBlur(radius=5))
    img = Image.alpha_composite(img, sh)

    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle(
        (pad, pad, pad + width, pad + height),
        radius=height // 2,
        fill=bg_rgba,
        outline=(*border_rgba[:3], min(115, border_rgba[3])),
        width=1,
    )
    font = get_font(font_size, bold=False)
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    tx = pad + (width - tw) * 0.5 - bbox[0]
    ty = pad + (height - th) * 0.5 - bbox[1]
    draw.text((tx, ty), text, font=font, fill=(*text_rgb, 255))
    return _pil_to_bgra(img)


@lru_cache(maxsize=32)
def make_text_badge(
    text: str,
    font_size: int = 34,
    text_rgb: tuple[int, int, int] = (255, 248, 236),
    subtext: str = "",
    sub_size: int = 20,
    sub_rgb: tuple[int, int, int] = (255, 215, 120),
    card_bg: Optional[tuple[int, int, int, int]] = None,
    border_rgba: tuple[int, int, int, int] = (255, 215, 102, 200),
) -> np.ndarray:
    """Create a cached crisp text banner with optional subtitle and glass card."""
    font = get_font(font_size, bold=True)
    sub_font = get_font(sub_size, bold=False)

    dummy = Image.new("RGBA", (10, 10), (0, 0, 0, 0))
    dd = ImageDraw.Draw(dummy)
    b1 = dd.textbbox((0, 0), text, font=font)
    w1, h1 = b1[2] - b1[0], b1[3] - b1[1]

    w2 = h2 = 0
    b2 = (0, 0, 0, 0)
    if subtext:
        b2 = dd.textbbox((0, 0), subtext, font=sub_font)
        w2, h2 = b2[2] - b2[0], b2[3] - b2[1]

    pad_x = 30 if card_bg else 14
    pad_y = 18 if card_bg else 10
    gap = 8 if subtext else 0
    cw = max(w1, w2) + pad_x * 2
    ch = h1 + h2 + gap + pad_y * 2

    img = Image.new("RGBA", (cw + 12, ch + 12), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    if card_bg is not None:
        draw.rounded_rectangle(
            (6, 6, 6 + cw, 6 + ch),
            radius=24,
            fill=card_bg,
            outline=border_rgba,
            width=2,
        )

    tx = 6 + (cw - w1) * 0.5 - b1[0]
    ty = 6 + pad_y - b1[1]
    if card_bg is None:
        draw.text((tx + 2, ty + 2), text, font=font, fill=(0, 0, 0, 165))
    draw.text((tx, ty), text, font=font, fill=(*text_rgb, 255))

    if subtext:
        sx = 6 + (cw - w2) * 0.5 - b2[0]
        sy = 6 + pad_y + h1 + gap - b2[1]
        if card_bg is None:
            draw.text((sx + 1, sy + 1), subtext, font=sub_font, fill=(0, 0, 0, 165))
        draw.text((sx, sy), subtext, font=sub_font, fill=(*sub_rgb, 255))

    return _pil_to_bgra(img)


@lru_cache(maxsize=4)
def make_vignette_mask(width: int, height: int) -> np.ndarray:
    """Precompute a subtle warm-cinematic vertical vignette multiplier."""
    y = np.linspace(-1.0, 1.0, height)[:, None]
    x = np.linspace(-1.0, 1.0, width)[None, :]
    r = np.sqrt((x * 0.95) ** 2 + (y * 0.85) ** 2)
    mask = np.clip(1.0 - 0.34 * (r ** 2.1), 0.58, 1.0).astype(np.float32)
    return mask[:, :, None]


def apply_vignette(frame_bgr: np.ndarray, mask: np.ndarray) -> None:
    """Apply subtle cinematic vignette darkening for crisp Reel readability."""
    frame_bgr[:] = np.clip(frame_bgr.astype(np.float32) * mask, 0, 255).astype(np.uint8)


def draw_progress_bar(
    frame_bgr: np.ndarray,
    center_x: int,
    center_y: int,
    width: int,
    height: int,
    progress: float,
    label: str,
) -> None:
    """Draw a sleek, thin frosted capsule progress bar (iOS/IG filter style)."""
    p = max(0.0, min(1.0, progress))
    bar_h = min(14, max(10, height // 2))
    r = bar_h // 2
    x0 = center_x - width // 2
    y0 = center_y - bar_h // 2
    x1 = center_x + width // 2
    y1 = center_y + bar_h // 2

    # Soft translucent track
    overlay = frame_bgr.copy()
    cv2.rectangle(overlay, (x0 + r, y0), (x1 - r, y1), (255, 250, 244), -1)
    cv2.circle(overlay, (x0 + r, center_y), r, (255, 250, 244), -1, cv2.LINE_AA)
    cv2.circle(overlay, (x1 - r, center_y), r, (255, 250, 244), -1, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.24, frame_bgr, 0.76, 0, frame_bgr)

    # Warm champagne-cream fill
    fill_w = int(width * p)
    if fill_w > r * 2:
        fx1 = x0 + fill_w
        fill_col = (182, 238, 255) if p < 0.99 else (195, 245, 215)
        cv2.rectangle(frame_bgr, (x0 + r, y0), (fx1 - r, y1), fill_col, -1)
        cv2.circle(frame_bgr, (x0 + r, center_y), r, fill_col, -1, cv2.LINE_AA)
        cv2.circle(frame_bgr, (fx1 - r, center_y), r, fill_col, -1, cv2.LINE_AA)
    elif fill_w > 0:
        cv2.circle(frame_bgr, (x0 + r, center_y), r, (182, 238, 255), -1, cv2.LINE_AA)

    badge = make_text_badge(label, font_size=18, text_rgb=(255, 250, 242))
    overlay_bgra(frame_bgr, badge, center_x, y0 - 22)


@lru_cache(maxsize=2)
def make_voucher_underlay(width: int, height: int, main_text: str, sub_text: str) -> np.ndarray:
    """Build the revealed voucher card beneath the metallic gold scratch foil."""
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    draw.rounded_rectangle(
        (0, 0, width - 1, height - 1),
        radius=26,
        fill=(24, 18, 36, 250),
        outline=(255, 215, 102, 255),
        width=4,
    )
    draw.rounded_rectangle(
        (12, 12, width - 13, height - 13),
        radius=18,
        outline=(255, 215, 102, 130),
        width=2,
    )

    tag_font = get_font(18, bold=True)
    main_font = get_font(28, bold=True)
    sub_font = get_font(18, bold=False)

    def _draw_centered(txt: str, y: int, fnt, color):
        bb = draw.textbbox((0, 0), txt, font=fnt)
        tw = bb[2] - bb[0]
        draw.text(((width - tw) * 0.5 - bb[0], y - bb[1]), txt, font=fnt, fill=color)

    _draw_centered("SECRET SANTA GOLDEN TICKET", 36, tag_font, (255, 215, 102, 255))
    _draw_centered(main_text, 92, main_font, (255, 252, 242, 255))
    _draw_centered(sub_text, 152, sub_font, (130, 245, 200, 255))

    return _pil_to_bgra(img)


@lru_cache(maxsize=2)
def make_date_invite_card(prompt: str, width: int = 540, height: int = 310) -> np.ndarray:
    """Create a warm, minimal cream cinema-invite card (printed paper aesthetic)."""
    img = Image.new("RGBA", (width + 28, height + 28), (0, 0, 0, 0))
    sh = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ImageDraw.Draw(sh).rounded_rectangle((14, 20, 14 + width, 20 + height), radius=24, fill=(0, 0, 0, 90))
    sh = sh.filter(ImageFilter.GaussianBlur(radius=10))
    img = Image.alpha_composite(img, sh)

    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle(
        (14, 14, 14 + width, 14 + height),
        radius=24,
        fill=(252, 247, 238, 244),
        outline=(210, 190, 160, 220),
        width=2,
    )
    draw.rounded_rectangle(
        (26, 26, width + 2, height + 2),
        radius=16,
        outline=(216, 198, 170, 170),
        width=1,
    )

    kicker_f = get_font(16, bold=False)
    title_f = get_font(31, bold=True)
    sub_f = get_font(17, bold=False)

    def _center(txt: str, y: int, fnt, col):
        bb = draw.textbbox((0, 0), txt, font=fnt)
        tw = bb[2] - bb[0]
        draw.text(((img.width - tw) * 0.5 - bb[0], y - bb[1]), txt, font=fnt, fill=col)

    _center("one last thing...", 48, kicker_f, (150, 96, 82, 255))
    _center(prompt, 102, title_f, (38, 28, 26, 255))
    _center("tap to answer", 158, sub_f, (118, 106, 98, 235))
    return _pil_to_bgra(img)


@lru_cache(maxsize=2)
def make_confirmed_ticket(title: str, subtext: str, width: int = 560, height: int = 216) -> np.ndarray:
    """Create a tactile warm-ivory printed cinema ticket stub."""
    img = Image.new("RGBA", (width + 28, height + 28), (0, 0, 0, 0))
    sh = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ImageDraw.Draw(sh).rounded_rectangle((14, 20, 14 + width, 20 + height), radius=20, fill=(0, 0, 0, 95))
    sh = sh.filter(ImageFilter.GaussianBlur(radius=10))
    img = Image.alpha_composite(img, sh)

    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle(
        (14, 14, 14 + width, 14 + height),
        radius=20,
        fill=(252, 247, 238, 248),
        outline=(185, 58, 66, 220),
        width=2,
    )
    draw.rounded_rectangle(
        (24, 24, width + 4, height + 4),
        radius=14,
        outline=(208, 184, 152, 185),
        width=1,
    )

    kicker_f = get_font(15, bold=True)
    main_f = get_font(25, bold=True)
    sub_f = get_font(18, bold=False)

    def _center(txt: str, y: int, fnt, col):
        bb = draw.textbbox((0, 0), txt, font=fnt)
        tw = bb[2] - bb[0]
        draw.text(((img.width - tw) * 0.5 - bb[0], y - bb[1]), txt, font=fnt, fill=col)

    _center("ADMIT TWO  •  CONFIRMED", 48, kicker_f, (185, 52, 62, 255))
    _center(title, 100, main_f, (36, 26, 24, 255))
    _center(subtext, 152, sub_f, (118, 100, 88, 255))
    return _pil_to_bgra(img)


def draw_inner_glow_beam(
    frame_bgr: np.ndarray,
    center_x: float,
    base_y: float,
    intensity: float,
    spread: float = 190.0,
    height: float = 340.0,
) -> None:
    """Render a soft golden volumetric light beam rising from an opening gift box."""
    t = max(0.0, min(1.0, intensity))
    if t <= 0.02:
        return

    h, w = frame_bgr.shape[:2]
    cx, by = int(center_x), int(base_y)
    top_y = max(0, int(by - height * (0.45 + 0.55 * t)))
    half_bot = int(120 * (0.7 + 0.3 * t))
    half_top = int(spread * (0.55 + 0.45 * t))

    glow = np.zeros_like(frame_bgr)
    poly = np.array(
        [
            [cx - half_bot, by],
            [cx + half_bot, by],
            [cx + half_top, top_y],
            [cx - half_top, top_y],
        ],
        dtype=np.int32,
    )
    cv2.fillConvexPoly(glow, poly, (95, 215, 255), lineType=cv2.LINE_AA)
    cv2.ellipse(glow, (cx, by - 6), (half_bot, 28), 0, 0, 360, (175, 240, 255), -1, cv2.LINE_AA)
    glow = cv2.GaussianBlur(glow, (0, 0), sigmaX=28, sigmaY=28)
    cv2.addWeighted(frame_bgr, 1.0, glow, 0.55 * t, 0, frame_bgr)


def draw_tension_line(
    frame_bgr: np.ndarray,
    p0: tuple[float, float],
    p1: tuple[float, float],
    ratio: float,
) -> None:
    """Draw a subtle glowing elastic tension arc while pulling a ribbon."""
    r = max(0.0, min(1.0, ratio))
    if r <= 0.05:
        return
    col = (
        int(100 + 80 * r),
        int(215 + 35 * r),
        int(255 - 80 * r),
    )
    a = (int(p0[0]), int(p0[1]))
    b = (int(p1[0]), int(p1[1]))
    cv2.line(frame_bgr, a, b, col, 3, cv2.LINE_AA)
    cv2.circle(frame_bgr, b, int(10 + 12 * r), col, 2, cv2.LINE_AA)


def draw_cursor(
    frame_bgr: np.ndarray,
    index_xy: Optional[tuple[float, float]],
    pinch_xy: Optional[tuple[float, float]],
    is_pinching: bool,
    sparkler_mode: bool = False,
) -> None:
    """Draw a minimal, delicate fingertip cursor."""
    if index_xy is not None and not sparkler_mode:
        ix, iy = int(index_xy[0]), int(index_xy[1])
        cv2.circle(frame_bgr, (ix, iy), 8, (245, 242, 238), 1, cv2.LINE_AA)
        cv2.circle(frame_bgr, (ix, iy), 2, (255, 255, 255), -1, cv2.LINE_AA)

    if pinch_xy is not None and is_pinching:
        px, py = int(pinch_xy[0]), int(pinch_xy[1])
        cv2.circle(frame_bgr, (px, py), 14, (235, 248, 240), 2, cv2.LINE_AA)
