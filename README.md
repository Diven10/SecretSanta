# Secret Santa AR Gift

An interactive **9:16 vertical (720×1280)** computer-vision AR web-cam experience built with **OpenCV, MediaPipe Tasks API, NumPy, Pillow, and Pygame**.

Unwrap a floating Secret Santa gift box using only your **smile and bare hands**—unlock it with your smile, untie the ribbon, lift the lid, wear a head-tracked Santa hat, draw neon fairy-lights in mid-air, scratch off a metallic gold voucher, and open a movie date invite with a runaway `NO` button.

---

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

On first run, the app **automatically**:
1. Downloads official MediaPipe models (`face_landmarker.task` & `hand_landmarker.task`) into `models/`.
2. Procedurally generates crisp transparent RGBA PNG assets into `assets/`.
3. Synthesizes lightweight festive WAV sound effects into `assets/sfx/` (with graceful silent fallback if no audio device is available).

---

## Interactive Flow

| State | Action | Effect |
| --- | --- | --- |
| **`LOCKED`** | Smile big to charge **Holiday Spirit: 0% → 100%** (hold ~0.7s) | Shatters the floating padlock with metallic shards |
| **`WRAPPED`** | Pinch the gold ribbon & drag `> 150px` away from the box | Ribbon flies off into the air |
| **`LID_LIFT`** | Pinch the lid & lift `> 120px` upward | Confetti explosion + ambient falling snow |
| **`EXPLORE`** | Tap the 4 floating gift pills: **HAT**, **WAND**, **VOUCHER**, **DATE** | Interact with all 4 AR gifts freely |
| **`CONFIRMED`** | Tap **`YES`** on the Movie Date invite | Huge confetti burst + **`SEAT RESERVED — DATE LOCKED IN`** ticket stub |

---

## Creator / Filming Hotkeys

| Key | Action |
| --- | --- |
| `L` | Toggle MediaPipe face/hand skeleton landmarks **ON / OFF** live |
| `R` | Reset the entire experience back to `LOCKED` |
| `SPACE` | Skip immediately to the next FSM state |
| `C` | Clear neon sparkler wand drawings |
| `Q` / `ESC` | Exit cleanly |

---

## Customization

Edit `config.py` to change:
- `VOUCHER_TEXT` (default: `"1x FREE POPCORN & SNACKS"`)
- `DATE_PROMPT` (default: `"Movie Date This Weekend?"`)
- `CONFIRMED_TEXT` (default: `"SEAT RESERVED — DATE LOCKED IN"`)
- Smoothing (`EMA_ALPHA`), pinch hysteresis (`PINCH_GRAB_PX`, `PINCH_RELEASE_PX`), and smile thresholds.

You can also replace any PNG inside `assets/` (`box_base.png`, `box_lid.png`, `ribbon.png`, `santa_hat.png`, `padlock.png`, `voucher_foil.png`) with your own custom artwork.

---

## Project Structure

```text
Secret_Santa/
├── config.py          # Centralized settings & customizable text
├── assets_gen.py      # Auto-downloader for models + procedural PNG/WAV generators
├── audio.py           # Non-blocking pygame.mixer wrapper with safe fallback
├── tracker.py         # MediaPipe Tasks API (FaceLandmarker + HandLandmarker)
├── particles.py       # Snow, confetti bursts, shards, and sparkler trails
├── renderer.py        # Vectorized NumPy alpha-blending & Pillow UI rendering
├── main.py            # Webcam loop, 9:16 crop, FSM, and creator hotkeys
├── requirements.txt
└── README.md
```
