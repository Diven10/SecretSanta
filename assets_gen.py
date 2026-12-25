"""Auto-downloader for MediaPipe models and procedural RGBA/WAV generators.

Generates polished transparent PNG assets on first run so the app works
immediately out of the box. Users can replace any PNG in `assets/` with
their own custom artwork without modifying code.
"""

from __future__ import annotations

import math
import random
import ssl
import struct
import urllib.request
import wave
from pathlib import Path
from typing import Iterable

from PIL import Image, ImageDraw, ImageFilter

import config


def ensure_directories() -> None:
    """Create required project directories if they do not exist."""
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    config.ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    config.SFX_DIR.mkdir(parents=True, exist_ok=True)


def _download_file(url: str, dest: Path, label: str) -> None:
    """Download a file atomically via a temp sibling file."""
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"[setup] Downloading {label} -> {dest.name} ...")
    try:
        try:
            import certifi

            ssl_ctx = ssl.create_default_context(cafile=certifi.where())
        except Exception:
            ssl_ctx = ssl.create_default_context()
        req = urllib.request.Request(url, headers={"User-Agent": "SecretSantaAR/1.0"})
        with urllib.request.urlopen(req, timeout=60, context=ssl_ctx) as resp, open(tmp, "wb") as out:
            total = int(resp.headers.get("Content-Length", "0") or 0)
            downloaded = 0
            while True:
                chunk = resp.read(65536)
                if not chunk:
                    break
                out.write(chunk)
                downloaded += len(chunk)
        if tmp.stat().st_size < 10_000:
            raise RuntimeError(f"Downloaded file for {label} looks too small.")
        tmp.replace(dest)
        size_mb = dest.stat().st_size / (1024 * 1024)
        print(f"[setup] Saved {dest.name} ({size_mb:.2f} MB)")
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise


def ensure_models() -> tuple[Path, Path]:
    """Ensure MediaPipe task model files exist locally."""
    ensure_directories()
    if not config.FACE_MODEL_PATH.exists():
        _download_file(config.FACE_MODEL_URL, config.FACE_MODEL_PATH, "FaceLandmarker model")
    if not config.HAND_MODEL_PATH.exists():
        _download_file(config.HAND_MODEL_URL, config.HAND_MODEL_PATH, "HandLandmarker model")
    return config.FACE_MODEL_PATH, config.HAND_MODEL_PATH


def _add_soft_shadow(img: Image.Image, offset=(0, 8), radius=10, alpha=110) -> Image.Image:
    """Add a subtle drop shadow behind an RGBA image."""
    shadow = Image.new("RGBA", img.size, (0, 0, 0, 0))
    sil = img.split()[3].point(lambda a: int(a * (alpha / 255.0)))
    shadow_layer = Image.new("RGBA", img.size, (0, 0, 0, 255))
    shadow_layer.putalpha(sil)
    shadow.paste(shadow_layer, offset, shadow_layer)
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=radius))
    return Image.alpha_composite(shadow, img)


def _generate_box_base(path: Path) -> None:
    """Generate a rich crimson-and-gold gift box base PNG."""
    w, h = 420, 320
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Main body with subtle horizontal shading
    x0, y0, x1, y1 = 46, 40, w - 46, h - 42
    for x in range(x0, x1):
        t = (x - x0) / max(1, (x1 - x0))
        shade = 0.80 + 0.25 * math.sin(t * math.pi)
        r = min(255, int(196 * shade))
        g = min(255, int(26 * shade))
        b = min(255, int(48 * shade))
        draw.line([(x, y0), (x, y1)], fill=(r, g, b, 255))

    # Rounded mask for body
    mask = Image.new("L", (w, h), 0)
    md = ImageDraw.Draw(mask)
    md.rounded_rectangle((x0, y0, x1, y1), radius=24, fill=255)
    body = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    body.paste(img, (0, 0), mask)
    img = body
    draw = ImageDraw.Draw(img)

    # Inner dark rim at top (visible when lid lifts)
    draw.rounded_rectangle((x0 + 10, y0 + 2, x1 - 10, y0 + 24), radius=8, fill=(95, 10, 22, 235))

    # Vertical gold satin stripe
    stripe_w = 54
    sx0 = w // 2 - stripe_w // 2
    sx1 = w // 2 + stripe_w // 2
    for x in range(sx0, sx1):
        t = (x - sx0) / max(1, stripe_w)
        sheen = 0.82 + 0.26 * math.sin(t * math.pi)
        draw.line(
            [(x, y0), (x, y1)],
            fill=(min(255, int(245 * sheen)), min(255, int(198 * sheen)), min(255, int(78 * sheen)), 255),
        )
    draw.line([(sx0, y0), (sx0, y1)], fill=(175, 130, 32, 220), width=2)
    draw.line([(sx1, y0), (sx1, y1)], fill=(175, 130, 32, 220), width=2)

    # Subtle gold sparkles printed on wrapping paper
    rng = random.Random(42)
    for _ in range(18):
        px = rng.randint(x0 + 22, x1 - 22)
        py = rng.randint(y0 + 36, y1 - 26)
        if sx0 - 16 <= px <= sx1 + 16:
            continue
        rad = rng.randint(3, 6)
        draw.ellipse((px - rad, py - rad, px + rad, py + rad), fill=(255, 224, 130, 120))

    # Crisp outline highlight
    draw.rounded_rectangle((x0, y0, x1, y1), radius=24, outline=(255, 185, 120, 95), width=2)

    img = _add_soft_shadow(img, offset=(0, 14), radius=14, alpha=120)
    img.save(path, "PNG")


def _generate_box_lid(path: Path) -> None:
    """Generate a matching overhanging crimson-and-gold gift box lid PNG."""
    w, h = 460, 180
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    x0, y0, x1, y1 = 36, 72, w - 36, h - 28
    # Lid top lid-cap gradient
    lid = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ld = ImageDraw.Draw(lid)
    for x in range(x0, x1):
        t = (x - x0) / max(1, (x1 - x0))
        shade = 0.85 + 0.25 * math.sin(t * math.pi)
        ld.line(
            [(x, y0), (x, y1)],
            fill=(min(255, int(222 * shade)), min(255, int(36 * shade)), min(255, int(58 * shade)), 255),
        )
    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).rounded_rectangle((x0, y0, x1, y1), radius=20, fill=255)
    img.paste(lid, (0, 0), mask)
    draw = ImageDraw.Draw(img)

    # Top gloss edge
    draw.rounded_rectangle((x0 + 8, y0 + 5, x1 - 8, y0 + 18), radius=6, fill=(255, 150, 160, 75))

    # Center vertical gold stripe on lid
    stripe_w = 58
    sx0 = w // 2 - stripe_w // 2
    sx1 = w // 2 + stripe_w // 2
    for x in range(sx0, sx1):
        t = (x - sx0) / max(1, stripe_w)
        sheen = 0.85 + 0.25 * math.sin(t * math.pi)
        draw.line(
            [(x, y0), (x, y1)],
            fill=(min(255, int(252 * sheen)), min(255, int(208 * sheen)), min(255, int(92 * sheen)), 255),
        )

    # Cute plush bow on top of the lid
    cx, cy = w // 2, y0 + 6
    draw.polygon([(cx - 10, cy - 6), (cx - 88, cy - 52), (cx - 98, cy + 4), (cx - 18, cy + 12)],
                 fill=(248, 198, 72, 255), outline=(182, 130, 26, 255))
    draw.polygon([(cx + 10, cy - 6), (cx + 88, cy - 52), (cx + 98, cy + 4), (cx + 18, cy + 12)],
                 fill=(248, 198, 72, 255), outline=(182, 130, 26, 255))
    draw.polygon([(cx - 18, cy - 4), (cx - 64, cy - 30), (cx - 68, cy - 2), (cx - 22, cy + 4)],
                 fill=(255, 228, 138, 220))
    draw.polygon([(cx + 18, cy - 4), (cx + 64, cy - 30), (cx + 68, cy - 2), (cx + 22, cy + 4)],
                 fill=(255, 228, 138, 220))
    draw.rounded_rectangle((cx - 22, cy - 16, cx + 22, cy + 20), radius=10,
                           fill=(255, 218, 98, 255), outline=(180, 128, 24, 255), width=3)

    draw.rounded_rectangle((x0, y0, x1, y1), radius=20, outline=(255, 200, 140, 110), width=2)
    img = _add_soft_shadow(img, offset=(0, 8), radius=10, alpha=110)
    img.save(path, "PNG")


def _generate_ribbon(path: Path) -> None:
    """Generate a golden pull-ribbon bow strap PNG."""
    w, h = 420, 150
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    cy = h // 2
    # Horizontal ribbon band
    for y in range(cy - 20, cy + 20):
        t = (y - (cy - 20)) / 40.0
        sheen = 0.80 + 0.30 * math.sin(t * math.pi)
        col = (min(255, int(252 * sheen)), min(255, int(206 * sheen)), min(255, int(84 * sheen)), 255)
        draw.line([(24, y), (w - 24, y)], fill=col)
    draw.rounded_rectangle((24, cy - 20, w - 24, cy + 20), radius=12, outline=(182, 130, 26, 220), width=2)

    # Ribbon tails
    draw.polygon([(w // 2 - 12, cy + 12), (w // 2 - 78, cy + 62), (w // 2 - 58, cy + 44), (w // 2 - 42, cy + 68), (w // 2, cy + 20)],
                 fill=(238, 184, 58, 255), outline=(172, 120, 22, 220))
    draw.polygon([(w // 2 + 12, cy + 12), (w // 2 + 78, cy + 62), (w // 2 + 58, cy + 44), (w // 2 + 42, cy + 68), (w // 2, cy + 20)],
                 fill=(238, 184, 58, 255), outline=(172, 120, 22, 220))

    # Central bow loops
    draw.ellipse((w // 2 - 96, cy - 48, w // 2 - 4, cy + 18), fill=(255, 214, 96, 255), outline=(178, 126, 24, 240), width=3)
    draw.ellipse((w // 2 + 4, cy - 48, w // 2 + 96, cy + 18), fill=(255, 214, 96, 255), outline=(178, 126, 24, 240), width=3)
    draw.ellipse((w // 2 - 76, cy - 32, w // 2 - 22, cy + 4), fill=(255, 236, 165, 210))
    draw.ellipse((w // 2 + 22, cy - 32, w // 2 + 76, cy + 4), fill=(255, 236, 165, 210))

    # Knot
    draw.rounded_rectangle((w // 2 - 24, cy - 24, w // 2 + 24, cy + 24), radius=12,
                           fill=(255, 224, 118, 255), outline=(168, 118, 22, 245), width=3)

    img = _add_soft_shadow(img, offset=(0, 6), radius=8, alpha=110)
    img.save(path, "PNG")


def _generate_santa_hat(path: Path) -> None:
    """Generate a plush, 3D-shaded velvet Santa hat with realistic fur trim & pom-pom."""
    import numpy as np

    w, h = 640, 500
    rng = random.Random(19)
    np_rng = np.random.default_rng(19)

    # Smooth curved Bezier-sampled velvet cone mask
    def _quad(p0, p1, p2, steps=28):
        pts = []
        for i in range(steps + 1):
            t = i / steps
            x = (1 - t) ** 2 * p0[0] + 2 * (1 - t) * t * p1[0] + t ** 2 * p2[0]
            y = (1 - t) ** 2 * p0[1] + 2 * (1 - t) * t * p1[1] + t ** 2 * p2[1]
            pts.append((x, y))
        return pts

    # Upper crown body
    crown_pts = (
        _quad((102, 368), (140, 148), (300, 68), 32)
        + _quad((300, 68), (448, 22), (546, 206), 32)
        + _quad((546, 206), (510, 222), (470, 198), 16)
        + _quad((470, 198), (402, 134), (366, 178), 18)
        + _quad((366, 178), (434, 248), (496, 368), 24)
        + [(102, 368)]
    )
    crown_mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(crown_mask).polygon(crown_pts, fill=255)
    crown_mask = crown_mask.filter(ImageFilter.GaussianBlur(radius=1.8))
    mask_arr = np.array(crown_mask, dtype=np.float32) / 255.0

    # 3D velvet lighting field across the hat body
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx - 295.0) / 215.0
    ny = (yy - 235.0) / 185.0

    # Main cylindrical form shading + soft top-left studio key light
    ridge = np.exp(-((nx + 0.32 - 0.16 * ny) ** 2) / 0.28) * np.clip(1.15 - 0.4 * ny, 0.25, 1.15)
    rim_light = np.exp(-((nx + 0.78 + 0.12 * ny) ** 2) / 0.06) * 0.38
    core_shadow = np.clip((nx - 0.05) * 0.9 + ny * 0.25, 0.0, 1.0)
    # Ambient crease shadow where the tail droops over
    crease = np.exp(-(((xx - 418.0) / 76.0) ** 2 + ((yy - 165.0) / 36.0) ** 2)) * 0.62
    # Brim contact shadow at the bottom of the velvet
    brim_ao = np.exp(-((yy - 365.0) / 34.0) ** 2) * 0.42
    # Subtle micro-velvet pile texture
    grain = np_rng.normal(0.0, 0.032, (h, w)).astype(np.float32)

    lum = 0.72 + 0.42 * ridge + rim_light - 0.38 * core_shadow - 0.45 * crease - brim_ao + grain
    lum = np.clip(lum, 0.18, 1.32)

    # Rich ruby-to-crimson velvet color ramp with warm bright highlights
    r = np.clip(182.0 * lum + 38.0 * ridge, 22, 248)
    g = np.clip(22.0 * (lum ** 1.35) + 34.0 * (ridge ** 2.2), 4, 120)
    b = np.clip(36.0 * (lum ** 1.25) + 30.0 * (ridge ** 2.2), 8, 125)

    velvet_rgba = np.zeros((h, w, 4), dtype=np.uint8)
    velvet_rgba[:, :, 0] = r.astype(np.uint8)
    velvet_rgba[:, :, 1] = g.astype(np.uint8)
    velvet_rgba[:, :, 2] = b.astype(np.uint8)
    velvet_rgba[:, :, 3] = (mask_arr * 255.0).astype(np.uint8)
    img = Image.fromarray(velvet_rgba, mode="RGBA")

    # Soft draped fold highlight on the drooping tail tip
    tail_hi = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    td = ImageDraw.Draw(tail_hi)
    td.line(
        _quad((288, 76), (432, 34), (528, 194), 24),
        fill=(255, 118, 128, 82),
        width=18,
    )
    tail_hi = tail_hi.filter(ImageFilter.GaussianBlur(radius=10))
    img = Image.alpha_composite(img, tail_hi)

    # Realistic darker fold shadow on underside of droop
    fold_sh = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    fd = ImageDraw.Draw(fold_sh)
    fd.line(
        _quad((355, 154), (425, 134), (492, 196), 20),
        fill=(65, 4, 14, 155),
        width=16,
    )
    fold_sh = fold_sh.filter(ImageFilter.GaussianBlur(radius=9))
    img = Image.alpha_composite(img, fold_sh)

    # Mask shadows/highlights strictly to velvet silhouette
    alpha_ch = np.array(img.split()[3], dtype=np.float32) * mask_arr
    img.putalpha(Image.fromarray(np.clip(alpha_ch, 0, 255).astype(np.uint8), mode="L"))

    # Fluffy shearling fur trim (multi-layered soft tufts + cool underside AO)
    fur_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    fur_draw = ImageDraw.Draw(fur_layer)

    # Soft base band so brim never shows gaps
    fur_draw.rounded_rectangle((74, 336, 524, 424), radius=44, fill=(230, 232, 238, 255))

    # Underside ambient occlusion tufts
    for i in range(28):
        fx = 86 + i * 15.8 + rng.uniform(-5, 5)
        fy = 400 + math.sin(i * 0.45) * 8 + rng.uniform(-4, 7)
        rad = rng.uniform(22, 30)
        shade = rng.randint(196, 214)
        fur_draw.ellipse((fx - rad, fy - rad, fx + rad, fy + rad), fill=(shade, shade + 2, shade + 10, 255))

    # Mid-body plush tufts
    for i in range(44):
        fx = 80 + i * 10.2 + rng.uniform(-6, 6)
        fy = 376 + math.sin(i * 0.35) * 10 + rng.uniform(-16, 16)
        rad = rng.uniform(20, 32)
        shade = rng.randint(232, 248)
        fur_draw.ellipse((fx - rad, fy - rad, fx + rad, fy + rad), fill=(shade, shade, min(255, shade + 4), 255))

    # Top sunlit cotton peaks
    for i in range(36):
        fx = 84 + i * 12.2 + rng.uniform(-6, 6)
        fy = 352 + math.sin(i * 0.32) * 8 + rng.uniform(-8, 12)
        rad = rng.uniform(14, 24)
        fur_draw.ellipse((fx - rad, fy - rad, fx + rad, fy + rad), fill=(255, 254, 252, 245))

    # Soft blur + wispy shearling fiber texture (no polka dots!)
    fur_soft = fur_layer.filter(ImageFilter.GaussianBlur(radius=5.0))
    fur_tex = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ftd = ImageDraw.Draw(fur_tex)
    for _ in range(950):
        tx = rng.uniform(76, 522)
        ty = rng.uniform(336, 422)
        ang = rng.uniform(-0.9, 0.9)
        length = rng.uniform(6.0, 15.0)
        x2 = tx + math.cos(ang + math.pi * 0.5) * length
        y2 = ty + math.sin(ang + math.pi * 0.5) * length
        val = rng.randint(224, 255)
        ftd.line([(tx, ty), (x2, y2)], fill=(val, val, min(255, val + 4), rng.randint(60, 130)), width=rng.randint(1, 3))
    fur_tex = fur_tex.filter(ImageFilter.GaussianBlur(radius=1.2))
    fur_final = Image.alpha_composite(fur_soft, fur_tex)

    # Mask fur micro-texture smoothly to fur silhouette
    fur_a = np.array(fur_soft.split()[3], dtype=np.uint8)
    ft_a = np.minimum(np.array(fur_final.split()[3], dtype=np.uint8), fur_a)
    fur_final.putalpha(Image.fromarray(ft_a, mode="L"))

    # Contact shadow just beneath brim (grounds hat naturally on forehead)
    brim_shadow = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    bsd = ImageDraw.Draw(brim_shadow)
    bsd.rounded_rectangle((84, 404, 514, 444), radius=20, fill=(10, 6, 12, 120))
    brim_shadow = brim_shadow.filter(ImageFilter.GaussianBlur(radius=14))
    img = Image.alpha_composite(img, brim_shadow)
    img = Image.alpha_composite(img, fur_final)

    # Plush 3D-shaded pom-pom hanging at the drooping tip
    px, py = 544.0, 224.0
    pom_shadow = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(pom_shadow).ellipse((px - 44, py - 34, px + 44, py + 52), fill=(35, 8, 12, 115))
    pom_shadow = pom_shadow.filter(ImageFilter.GaussianBlur(radius=10))
    img = Image.alpha_composite(img, pom_shadow)

    pom = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    pd = ImageDraw.Draw(pom)
    for _ in range(46):
        ang = rng.uniform(0, math.tau)
        dist = rng.uniform(0, 30)
        ox = px + math.cos(ang) * dist
        oy = py + math.sin(ang) * dist
        rad = rng.uniform(13, 22)
        # Brighter on upper-left, softer cool shadow on lower-right
        lit = 1.0 - max(0.0, (math.cos(ang) * 0.45 + math.sin(ang) * 0.55) * 0.5 + 0.15)
        shade = int(206 + 49 * lit)
        pd.ellipse((ox - rad, oy - rad, ox + rad, oy + rad), fill=(shade, shade, min(255, shade + 4), 255))
    pom = pom.filter(ImageFilter.GaussianBlur(radius=4.0))

    # Fine wispy cotton fibers on pom-pom
    fluff = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    fld = ImageDraw.Draw(fluff)
    for _ in range(260):
        ang = rng.uniform(0, math.tau)
        dist = rng.uniform(4, 38)
        fx = px + math.cos(ang) * dist
        fy = py + math.sin(ang) * dist
        length = rng.uniform(7.0, 14.0)
        x2 = fx + math.cos(ang) * length
        y2 = fy + math.sin(ang) * length
        v = rng.randint(228, 255)
        fld.line([(fx, fy), (x2, y2)], fill=(v, v, 255, rng.randint(70, 150)), width=rng.randint(1, 3))
    fluff = fluff.filter(ImageFilter.GaussianBlur(radius=1.0))
    pom = Image.alpha_composite(pom, fluff)
    img = Image.alpha_composite(img, pom)

    # Gentle overall depth shadow
    img = _add_soft_shadow(img, offset=(0, 10), radius=14, alpha=110)
    img.save(path, "PNG")


def _generate_padlock(path: Path) -> None:
    """Generate a shiny metallic gold padlock PNG."""
    w, h = 180, 210
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Steel shackle
    draw.arc((44, 18, 136, 128), start=180, end=360, fill=(215, 222, 235, 255), width=20)
    draw.arc((44, 18, 136, 128), start=195, end=315, fill=(255, 255, 255, 190), width=6)
    draw.rectangle((44, 68, 64, 108), fill=(200, 208, 222, 255))
    draw.rectangle((116, 68, 136, 108), fill=(200, 208, 222, 255))

    # Gold lock body
    body_rect = (30, 92, 150, 188)
    for x in range(body_rect[0], body_rect[2]):
        t = (x - body_rect[0]) / (body_rect[2] - body_rect[0])
        sheen = 0.78 + 0.30 * math.sin(t * math.pi)
        draw.line(
            [(x, body_rect[1]), (x, body_rect[3])],
            fill=(min(255, int(248 * sheen)), min(255, int(198 * sheen)), min(255, int(68 * sheen)), 255),
        )
    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).rounded_rectangle(body_rect, radius=22, fill=255)
    body = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    body.paste(img, (0, 0), mask)
    img = body
    draw = ImageDraw.Draw(img)

    # Re-draw shackle top cleanly on top of mask
    draw.arc((44, 18, 136, 128), start=180, end=360, fill=(215, 222, 235, 255), width=20)
    draw.arc((44, 18, 136, 128), start=195, end=315, fill=(255, 255, 255, 190), width=6)
    draw.rectangle((44, 68, 64, 96), fill=(200, 208, 222, 255))
    draw.rectangle((116, 68, 136, 96), fill=(200, 208, 222, 255))

    # Keyhole
    draw.ellipse((78, 120, 102, 144), fill=(52, 34, 14, 255))
    draw.polygon([(84, 138), (96, 138), (100, 168), (80, 168)], fill=(52, 34, 14, 255))

    draw.rounded_rectangle(body_rect, radius=22, outline=(255, 240, 175, 180), width=3)
    img = _add_soft_shadow(img, offset=(0, 8), radius=10, alpha=125)
    img.save(path, "PNG")


def _generate_voucher_foil(path: Path) -> None:
    """Generate a brushed metallic gold scratch-off foil texture PNG."""
    w, h = config.VOUCHER_WIDTH, config.VOUCHER_HEIGHT
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Diagonal metallic gold gradient
    for y in range(h):
        for x in range(0, w, 2):
            diag = (x * 0.7 + y * 1.4) / (w * 0.7 + h * 1.4)
            wave_val = 0.5 + 0.5 * math.sin(diag * math.pi * 3.8)
            grain = ((x * 37 + y * 17) % 19) - 9
            r = max(145, min(255, int(198 + 52 * wave_val + grain * 0.6)))
            g = max(110, min(240, int(156 + 56 * wave_val + grain * 0.5)))
            b = max(35, min(145, int(54 + 58 * wave_val + grain * 0.4)))
            draw.line([(x, y), (x + 1, y)], fill=(r, g, b, 255))

    # Subtle diagonal sparkle stripes
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    for offset in range(-h, w + h, 56):
        od.line([(offset, 0), (offset - h, h)], fill=(255, 250, 210, 42), width=14)
    img = Image.alpha_composite(img, overlay)

    # Round the corners cleanly
    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, w - 1, h - 1), radius=26, fill=255)
    rounded = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    rounded.paste(img, (0, 0), mask)

    # Inner decorative gold border
    rd = ImageDraw.Draw(rounded)
    rd.rounded_rectangle((10, 10, w - 11, h - 11), radius=20, outline=(255, 245, 200, 165), width=2)
    rd.rounded_rectangle((2, 2, w - 3, h - 3), radius=25, outline=(145, 102, 22, 210), width=3)

    rounded.save(path, "PNG")


def ensure_assets() -> dict[str, Path]:
    """Ensure all procedural RGBA PNG assets exist in `assets/`."""
    ensure_directories()
    generators = {
        "box_base.png": _generate_box_base,
        "box_lid.png": _generate_box_lid,
        "ribbon.png": _generate_ribbon,
        "santa_hat.png": _generate_santa_hat,
        "padlock.png": _generate_padlock,
        "voucher_foil.png": _generate_voucher_foil,
    }
    paths: dict[str, Path] = {}
    for name, fn in generators.items():
        dest = config.ASSETS_DIR / name
        if not dest.exists():
            print(f"[setup] Generating asset -> {name}")
            fn(dest)
        paths[name] = dest
    return paths


def _write_wav(path: Path, samples: Iterable[float], sample_rate: int = 22050) -> None:
    """Write normalized float samples [-1, 1] to a mono 16-bit PCM WAV file."""
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        frames = bytearray()
        for s in samples:
            clamped = max(-1.0, min(1.0, s))
            frames += struct.pack("<h", int(clamped * 32767))
        wf.writeframes(bytes(frames))


def _tone_seq(notes: list[tuple[float, float, float]], sample_rate: int = 22050) -> list[float]:
    """Synthesize a sequence of (freq_hz, duration_s, volume) chimes."""
    out: list[float] = []
    for freq, dur, vol in notes:
        n = int(dur * sample_rate)
        for i in range(n):
            t = i / sample_rate
            env = min(1.0, i / 120.0) * math.exp(-4.5 * (t / max(0.01, dur)))
            val = math.sin(2 * math.pi * freq * t) + 0.35 * math.sin(4 * math.pi * freq * t)
            out.append(val * vol * env)
    return out


def ensure_sfx() -> dict[str, Path]:
    """Synthesize lightweight festive WAV sound effects into `assets/sfx/`."""
    ensure_directories()
    sr = 22050
    specs = {
        "unlock.wav": lambda: _tone_seq([(523.25, 0.12, 0.32), (659.25, 0.12, 0.32), (783.99, 0.18, 0.35), (1046.5, 0.35, 0.38)], sr),
        "ribbon.wav": lambda: _tone_seq([(392.0, 0.10, 0.25), (587.33, 0.18, 0.30)], sr),
        "pop.wav": lambda: [
            (math.sin(2 * math.pi * (180 + 520 * (1 - i / (0.28 * sr))) * (i / sr))
             * math.exp(-10.0 * (i / (0.28 * sr))) * 0.48)
            for i in range(int(0.28 * sr))
        ],
        "snap.wav": lambda: _tone_seq([(880.0, 0.08, 0.30), (1174.66, 0.18, 0.30)], sr),
        "sparkle.wav": lambda: _tone_seq([(1318.5, 0.07, 0.18), (1567.98, 0.07, 0.18), (2093.0, 0.14, 0.20)], sr),
        "confirm.wav": lambda: _tone_seq([
            (523.25, 0.12, 0.34), (659.25, 0.12, 0.34), (783.99, 0.14, 0.36),
            (1046.5, 0.22, 0.40), (1318.5, 0.42, 0.36),
        ], sr),
        "button.wav": lambda: _tone_seq([(740.0, 0.06, 0.22)], sr),
    }
    paths: dict[str, Path] = {}
    for name, gen in specs.items():
        dest = config.SFX_DIR / name
        if not dest.exists():
            _write_wav(dest, gen(), sample_rate=sr)
        paths[name] = dest
    return paths


def ensure_all() -> None:
    """Convenience entrypoint to prepare models, PNG assets, and SFX."""
    ensure_models()
    ensure_assets()
    ensure_sfx()


if __name__ == "__main__":
    ensure_all()
    print("[setup] All models, assets, and sound effects are ready!")
