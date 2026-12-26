"""Secret Santa AR Gift — 9:16 Vertical Interactive Computer Vision App.

Run:
    python main.py

Creator Hotkeys:
    L       Toggle MediaPipe face/hand landmarks ON/OFF
    R       Reset entire experience back to LOCKED
    SPACE   Skip to next FSM state
    C       Clear sparkler wand drawings
    Q / ESC Exit cleanly
"""

from __future__ import annotations

import math
import random
import time
from enum import Enum
from typing import Optional

import cv2
import numpy as np

import assets_gen
import config
from audio import SoundManager
from particles import ParticleSystem
from renderer import (
    apply_vignette,
    draw_cursor,
    draw_inner_glow_beam,
    draw_progress_bar,
    draw_tension_line,
    load_rgba_bgra,
    make_confirmed_ticket,
    make_date_invite_card,
    make_pill_sprite,
    make_text_badge,
    make_vignette_mask,
    make_voucher_underlay,
    overlay_bgra,
)
from tracker import TrackingResult, VisionTracker


class State(Enum):
    LOCKED = 0
    WRAPPED = 1
    LID_LIFT = 2
    EXPLORE = 3
    CONFIRMED = 4


def crop_to_vertical_canvas(frame: np.ndarray, out_w: int, out_h: int) -> np.ndarray:
    """Mirror horizontally, then center-crop and resize cleanly to 9:16."""
    mirrored = cv2.flip(frame, 1)
    h, w = mirrored.shape[:2]
    target_aspect = out_w / out_h
    src_aspect = w / h

    if src_aspect > target_aspect:
        new_w = int(h * target_aspect)
        x0 = (w - new_w) // 2
        cropped = mirrored[:, x0 : x0 + new_w]
    else:
        new_h = int(w / target_aspect)
        y0 = (h - new_h) // 2
        cropped = mirrored[y0 : y0 + new_h, :]

    return cv2.resize(cropped, (out_w, out_h), interpolation=cv2.INTER_LINEAR)


class SecretSantaARApp:
    """Main interactive AR state machine and render loop."""

    GIFT_IDS = ["hat", "wand", "voucher", "date"]
    GIFT_LABELS = {
        "hat": "HAT",
        "wand": "WAND",
        "voucher": "VOUCHER",
        "date": "DATE",
    }
    MYSTERY_TAB_LABELS = {
        "hat": "GIFT #1",
        "wand": "GIFT #2",
        "date": "GIFT #3",
        "voucher": "VOUCHER",
    }

    def __init__(self) -> None:
        # 1. Zero-crash out-of-the-box setup
        face_model, hand_model = assets_gen.ensure_models()
        asset_paths = assets_gen.ensure_assets()
        sfx_paths = assets_gen.ensure_sfx()

        # 2. Subsystems
        self.tracker = VisionTracker(face_model, hand_model)
        self.sound = SoundManager(sfx_paths)
        self.particles = ParticleSystem(config.CANVAS_WIDTH, config.CANVAS_HEIGHT)
        self.vignette = make_vignette_mask(config.CANVAS_WIDTH, config.CANVAS_HEIGHT)

        # 3. Preloaded RGBA/BGRA sprites
        self.spr_box_base = load_rgba_bgra(asset_paths["box_base.png"])
        self.spr_box_lid = load_rgba_bgra(asset_paths["box_lid.png"])
        self.spr_ribbon = load_rgba_bgra(asset_paths["ribbon.png"])
        self.spr_hat = load_rgba_bgra(asset_paths["santa_hat.png"])
        self.spr_padlock = load_rgba_bgra(asset_paths["padlock.png"])
        self.spr_foil_master = load_rgba_bgra(asset_paths["voucher_foil.png"])

        # Prebuilt UI sprites
        self.voucher_underlay = make_voucher_underlay(
            config.VOUCHER_WIDTH,
            config.VOUCHER_HEIGHT,
            config.VOUCHER_TEXT,
            config.VOUCHER_SUBTEXT,
        )
        self.date_card = make_date_invite_card(config.DATE_PROMPT)
        self.confirmed_ticket = make_confirmed_ticket(
            config.CONFIRMED_TEXT, config.CONFIRMED_SUBTEXT
        )
        self.btn_yes = make_pill_sprite(
            "Yes", 164, 60, (186, 48, 60, 245), (255, 220, 220, 120), text_rgb=(255, 250, 244), font_size=24
        )
        self.btn_no = make_pill_sprite(
            "No", 142, 60, (236, 228, 218, 235), (180, 168, 156, 150), text_rgb=(68, 56, 52), font_size=22
        )

        # Gift tab pill positions in EXPLORE state
        tab_y = 1105
        xs = [110, 276, 444, 610]
        self.gift_tab_pos = {gid: (x, tab_y) for gid, x in zip(self.GIFT_IDS, xs)}
        self.back_pill_pos = (118, 1020)

        # Floating home anchors for 3 mini gift boxes + floating voucher
        self.float_anchors: dict[str, tuple[float, float]] = {
            "hat": (175.0, 690.0),
            "wand": (545.0, 690.0),
            "date": (195.0, 910.0),
            "voucher": (515.0, 910.0),
        }

        # Runtime flags
        self.show_landmarks = False
        self.fps_ema = float(config.TARGET_FPS)

        self.reset()

    def reset(self) -> None:
        """Reset the entire FSM and all interactive AR gifts for fast retakes."""
        self.state = State.LOCKED
        self.state_time = 0.0
        self.elapsed = 0.0

        # LOCKED state
        self.smile_progress = 0.0
        self.smile_hold_timer = 0.0

        # WRAPPED state
        self.ribbon_pos = [float(config.BOX_CENTER_X), float(config.BOX_CENTER_Y - 10)]
        self.ribbon_grabbed = False
        self.ribbon_fly_vel = [0.0, 0.0]
        self.ribbon_opacity = 1.0
        self.ribbon_flying = False

        # LID_LIFT state
        self.lid_pos = [float(config.BOX_CENTER_X), float(config.BOX_CENTER_Y - 122)]
        self.lid_grabbed = False
        self.lid_popped = False
        self.lid_vel = [0.0, 0.0]
        self.lid_angle = 0.0
        self.lid_spin = 165.0
        self.lid_opacity = 1.0
        self.box_recoil = 0.0
        self.box_glow_flash = 0.0

        # Sequential EXPLORE state: spawn one mystery gift at a time
        # Order guarantees Movie Date Invite is ALWAYS the grand finale!
        self.gift_sequence = ["hat", "wand", "voucher", "date"]
        self.gift_index = 0
        self.gift_unwrapped = False
        self.active_gift: Optional[str] = None
        self.last_tab_switch_t = -1.0
        self.opened_gifts: set[str] = set()
        self.float_spawn_t = 0.0
        self.spawn_pos = [float(config.BOX_CENTER_X), float(config.BOX_CENTER_Y - 80)]
        self.spawn_grabbed = False
        self.hat_next_timer = 0.0
        self.next_pill_pos = (config.CANVAS_WIDTH // 2, 1135)
        self.flying_mini_lids: list[dict[str, float]] = []
        self.float_pos: dict[str, list[float]] = {
            gid: [float(config.BOX_CENTER_X), float(config.BOX_CENTER_Y - 80)]
            for gid in self.GIFT_IDS
        }
        self.float_grabbed_id: Optional[str] = None

        # Gift 1: Santa Hat
        self.hat_pos = [float(config.CANVAS_WIDTH // 2), 820.0]
        self.hat_grabbed = False
        self.hat_worn = False

        # Gift 2: Sparkler Wand
        self.sparkler_points: list[tuple[float, float, float]] = []  # (x, y, timestamp)
        self.last_spark_sfx_t = -1.0

        # Gift 3: Scratch-Off Voucher
        self.foil_live = self.spr_foil_master.copy()
        self.foil_alpha = np.ascontiguousarray(self.spr_foil_master[:, :, 3].copy())
        self.foil_opaque_total = max(1, int(np.count_nonzero(self.foil_alpha > 0)))
        self.last_scratch_pt: Optional[tuple[int, int]] = None
        self.voucher_scratched_pct = 0.0

        # Gift 4: Movie Date Invite & Runaway NO button
        self.yes_pos = (config.CANVAS_WIDTH // 2 - 128, 920)
        self.no_pos = [float(config.CANVAS_WIDTH // 2 + 132), 920.0]
        self.no_target = [float(config.CANVAS_WIDTH // 2 + 132), 920.0]
        self.no_last_dodge_t = -1.0

        self.particles.clear_all()

    def advance_state(self) -> None:
        """Advance immediately to the next FSM state (for SPACE hotkey)."""
        if self.state == State.LOCKED:
            self.particles.spawn_shatter(config.BOX_CENTER_X, config.BOX_CENTER_Y - 60, count=42)
            self.sound.play("unlock")
            self.state = State.WRAPPED
            self.state_time = 0.0
        elif self.state == State.WRAPPED:
            self.sound.play("ribbon")
            self.ribbon_flying = True
            self.ribbon_fly_vel = [480.0, -340.0]
            self.state = State.LID_LIFT
            self.state_time = 0.0
        elif self.state == State.LID_LIFT:
            self.sound.play("pop")
            self.particles.spawn_confetti(config.BOX_CENTER_X, config.BOX_CENTER_Y - 120, count=115)
            self.particles.start_snow()
            self.lid_popped = True
            self.lid_vel = [180.0, -780.0]
            self.lid_spin = 180.0
            self.box_glow_flash = 1.0
            self._launch_floating_gifts()
            self.state = State.EXPLORE
            self.state_time = 0.0
        elif self.state == State.EXPLORE:
            # SPACE advances through gifts one-by-one before finishing in CONFIRMED
            if self.gift_index < len(self.gift_sequence) - 1:
                self._spawn_next_gift()
            elif not self.gift_unwrapped:
                self.gift_unwrapped = True
                self.active_gift = self.gift_sequence[self.gift_index]
                self.opened_gifts.add(self.active_gift)
                self.sound.play("pop")
                self.particles.spawn_confetti(config.CANVAS_WIDTH // 2, 780, count=90, speed=520.0)
            else:
                self.sound.play("confirm")
                self.particles.spawn_confetti(config.CANVAS_WIDTH // 2, 760, count=140, speed=620.0)
                self.state = State.CONFIRMED
                self.state_time = 0.0
        elif self.state == State.CONFIRMED:
            self.reset()

    def _launch_floating_gifts(self) -> None:
        """Start sequential gift reveal at Gift #1 (Santa Hat)."""
        self.gift_index = 0
        self.gift_unwrapped = False
        self.active_gift = None
        self.spawn_grabbed = False
        self.float_spawn_t = 0.0
        self.hat_next_timer = 0.0
        self.spawn_pos = [float(config.BOX_CENTER_X), float(config.BOX_CENTER_Y - 80)]

    def _spawn_next_gift(self) -> None:
        """Advance to the next mystery gift in the curated sequence."""
        self.gift_index = min(len(self.gift_sequence) - 1, self.gift_index + 1)
        self.gift_unwrapped = False
        self.active_gift = None
        self.spawn_grabbed = False
        self.float_spawn_t = 0.0
        self.hat_next_timer = 0.0
        self.spawn_pos = [float(config.CANVAS_WIDTH // 2), 920.0]
        self.particles.spawn_spark(config.CANVAS_WIDTH // 2, 820.0, count=22)
        self.sound.play("snap", volume=0.6)

    def _spawn_mini_lid_pop(self, x: float, y: float) -> None:
        """Launch a flying mini gift lid with spin & gravity when unpacking a gift."""
        self.flying_mini_lids.append(
            {
                "x": x,
                "y": y - 26.0,
                "vx": random.uniform(-140.0, 140.0),
                "vy": random.uniform(-520.0, -390.0),
                "angle": random.uniform(-8.0, 8.0),
                "spin": random.choice([-1.0, 1.0]) * random.uniform(190.0, 310.0),
                "opacity": 1.0,
                "scale": 0.44,
            }
        )

    def clear_sparkler(self) -> None:
        self.sparkler_points.clear()

    def _dist(self, a: tuple[float, float], b: tuple[float, float]) -> float:
        return math.hypot(a[0] - b[0], a[1] - b[1])

    def update_and_render(self, frame: np.ndarray, tracking: TrackingResult, dt: float) -> np.ndarray:
        """Update FSM logic and render AR layers on the 720x1280 vertical canvas."""
        self.elapsed += dt
        self.state_time += dt

        # Subtle vignette keeps text & golden particles popping over any room lighting
        apply_vignette(frame, self.vignette)

        # Update particle engine
        self.particles.update(dt)

        # Always draw the worn Santa hat across EXPLORE / CONFIRMED (and even earlier if worn)
        if self.hat_worn and tracking.face.detected and tracking.face.forehead_xy is not None:
            fx, fy = tracking.face.forehead_xy
            hat_scale = (tracking.face.head_width / self.spr_hat.shape[1]) * config.HAT_SCALE_MULTIPLIER
            hat_scale = max(0.38, min(1.65, hat_scale))
            # Rotate around the fur brim center (299, 382) inside 640x500 santa_hat.png
            brim_dx = (299.0 - self.spr_hat.shape[1] * 0.5) * hat_scale
            brim_dy = (382.0 - self.spr_hat.shape[0] * 0.5) * hat_scale
            rad = math.radians(tracking.face.head_roll_deg)
            c, s = math.cos(rad), math.sin(rad)
            draw_x = fx - (brim_dx * c - brim_dy * s)
            draw_y = fy - (brim_dx * s + brim_dy * c)
            overlay_bgra(
                frame,
                self.spr_hat,
                draw_x,
                draw_y,
                scale=hat_scale,
                angle_deg=tracking.face.head_roll_deg,
            )

        # Render persistent flying ribbon or popping lid transitions
        if self.ribbon_flying and self.ribbon_opacity > 0.02:
            self.ribbon_pos[0] += self.ribbon_fly_vel[0] * dt
            self.ribbon_pos[1] += self.ribbon_fly_vel[1] * dt
            self.ribbon_fly_vel[1] += 600.0 * dt
            self.ribbon_opacity = max(0.0, self.ribbon_opacity - dt * 1.8)
            overlay_bgra(
                frame,
                self.spr_ribbon,
                self.ribbon_pos[0],
                self.ribbon_pos[1],
                angle_deg=18.0 + (1.0 - self.ribbon_opacity) * 45.0,
                opacity=self.ribbon_opacity,
            )

        # State-specific update & render
        if self.state == State.LOCKED:
            self._handle_locked(frame, tracking, dt)
        elif self.state == State.WRAPPED:
            self._handle_wrapped(frame, tracking, dt)
        elif self.state == State.LID_LIFT:
            self._handle_lid_lift(frame, tracking, dt)
        elif self.state == State.EXPLORE:
            self._handle_explore(frame, tracking, dt)
        elif self.state == State.CONFIRMED:
            self._handle_confirmed(frame, tracking, dt)

        # Decay box recoil & glow flash
        self.box_recoil = max(0.0, self.box_recoil - dt * 3.8)
        self.box_glow_flash = max(0.0, self.box_glow_flash - dt * 1.4)

        # Render flying lid if transitioning out of LID_LIFT
        if self.lid_popped and self.lid_opacity > 0.02:
            self.lid_pos[0] += self.lid_vel[0] * dt
            self.lid_pos[1] += self.lid_vel[1] * dt
            self.lid_vel[1] += 940.0 * dt
            self.lid_angle += self.lid_spin * dt
            self.lid_opacity = max(0.0, self.lid_opacity - dt * 1.05)
            overlay_bgra(
                frame,
                self.spr_box_lid,
                self.lid_pos[0],
                self.lid_pos[1],
                angle_deg=self.lid_angle,
                opacity=self.lid_opacity,
            )

        # Render any popping mini-gift lids from unpacked floating gifts
        if self.flying_mini_lids:
            alive_lids = []
            for lid in self.flying_mini_lids:
                lid["x"] += lid["vx"] * dt
                lid["y"] += lid["vy"] * dt
                lid["vy"] += 1020.0 * dt
                lid["angle"] += lid["spin"] * dt
                lid["opacity"] -= dt * 1.45
                if lid["opacity"] > 0.02:
                    overlay_bgra(
                        frame,
                        self.spr_box_lid,
                        lid["x"],
                        lid["y"],
                        scale=lid["scale"],
                        angle_deg=lid["angle"],
                        opacity=lid["opacity"],
                    )
                    alive_lids.append(lid)
            self.flying_mini_lids = alive_lids

        if self.box_glow_flash > 0.02:
            draw_inner_glow_beam(
                frame,
                config.BOX_CENTER_X,
                config.BOX_CENTER_Y - 10,
                intensity=self.box_glow_flash,
                spread=260.0,
                height=440.0,
            )

        # Always draw fading neon sparkler trail if any points remain
        self._render_sparkler_trail(frame)

        # Render particles & ambient snow
        self.particles.render(frame)

        # Optional proof-shot landmarks (`L` hotkey)
        if self.show_landmarks:
            VisionTracker.draw_debug_landmarks(frame, tracking)

        # Minimal hand cursor
        if tracking.hand.detected:
            draw_cursor(
                frame,
                tracking.hand.index_xy,
                tracking.hand.pinch_xy,
                tracking.hand.is_pinching,
                sparkler_mode=(self.state == State.EXPLORE and self.active_gift == "wand"),
            )

        # Subtle top header title
        self._draw_header(frame)

        return frame

    def _draw_header(self, frame: np.ndarray) -> None:
        title = make_text_badge(
            "Secret Santa",
            font_size=26,
            text_rgb=(255, 250, 244),
        )
        overlay_bgra(frame, title, config.CANVAS_WIDTH // 2, 48)

        if self.show_landmarks:
            tag = make_text_badge(
                "landmarks on",
                font_size=14,
                text_rgb=(235, 248, 240),
            )
            overlay_bgra(frame, tag, 86, 86)

    def _handle_locked(self, frame: np.ndarray, tracking: TrackingResult, dt: float) -> None:
        bob = math.sin(self.elapsed * 2.6) * 10.0
        bx, by = config.BOX_CENTER_X, config.BOX_CENTER_Y + bob

        # Gift box + lid + ribbon + padlock
        overlay_bgra(frame, self.spr_box_base, bx, by + 22)
        overlay_bgra(frame, self.spr_box_lid, bx, by - 118)
        overlay_bgra(frame, self.spr_ribbon, bx, by + 2)
        overlay_bgra(frame, self.spr_padlock, bx, by - 46, scale=0.88 + 0.04 * math.sin(self.elapsed * 5.0))

        # Charge Holiday Spirit bar from smile blendshapes
        smiling = tracking.face.detected and tracking.face.smile_score >= config.SMILE_THRESHOLD
        if smiling:
            self.smile_progress = min(1.0, self.smile_progress + config.SMILE_CHARGE_RATE * dt)
        else:
            self.smile_progress = max(0.0, self.smile_progress - config.SMILE_DECAY_RATE * dt)

        if self.smile_progress >= 0.995:
            self.smile_hold_timer += dt
            if self.smile_hold_timer >= config.SMILE_HOLD_SECONDS:
                self.particles.spawn_shatter(bx, by - 46, count=48)
                self.sound.play("unlock")
                self.state = State.WRAPPED
                self.state_time = 0.0
                return
        else:
            self.smile_hold_timer = 0.0

        pct = int(self.smile_progress * 100)
        label = f"smile to unlock  ·  {pct}%" if not smiling else f"keep smiling  ·  {pct}%"
        draw_progress_bar(frame, config.CANVAS_WIDTH // 2, 1135, 360, 24, self.smile_progress, label)

    def _handle_wrapped(self, frame: np.ndarray, tracking: TrackingResult, dt: float) -> None:
        bob = math.sin(self.elapsed * 2.2) * 6.0
        bx, by = config.BOX_CENTER_X, config.BOX_CENTER_Y + bob

        hand = tracking.hand
        if hand.detected and hand.pinch_xy is not None:
            px, py = hand.pinch_xy
            if hand.is_pinching:
                if not self.ribbon_grabbed and self._dist((px, py), (self.ribbon_pos[0], self.ribbon_pos[1])) < 145:
                    self.ribbon_grabbed = True
                if self.ribbon_grabbed:
                    self.ribbon_pos[0] = px
                    self.ribbon_pos[1] = py
            else:
                self.ribbon_grabbed = False
        else:
            self.ribbon_grabbed = False

        if not self.ribbon_grabbed:
            # Gently spring ribbon back toward box center if released too early
            self.ribbon_pos[0] += (bx - self.ribbon_pos[0]) * min(1.0, dt * 8.0)
            self.ribbon_pos[1] += ((by + 2) - self.ribbon_pos[1]) * min(1.0, dt * 8.0)

        dx_pull = self.ribbon_pos[0] - bx
        dy_pull = self.ribbon_pos[1] - (by + 2)
        pull_dist = math.hypot(dx_pull, dy_pull)
        ratio = min(1.0, pull_dist / config.RIBBON_PULL_PX)

        # Realistic physical tension: box subtly shifts & tilts toward your pull
        tug_x = dx_pull * 0.14 * ratio
        tug_y = dy_pull * 0.08 * ratio
        box_tilt = max(-8.0, min(8.0, dx_pull * 0.045))
        box_scale = 1.0 + 0.025 * ratio

        overlay_bgra(frame, self.spr_box_base, bx + tug_x, by + 22 + tug_y, scale=box_scale, angle_deg=box_tilt)
        overlay_bgra(frame, self.spr_box_lid, bx + tug_x * 1.15, by - 118 + tug_y, scale=box_scale, angle_deg=box_tilt * 1.1)

        if pull_dist > 14:
            draw_tension_line(frame, (bx + tug_x, by + 2 + tug_y), (self.ribbon_pos[0], self.ribbon_pos[1]), ratio)
            if self.ribbon_grabbed and random.random() < 0.35:
                self.particles.spawn_spark(self.ribbon_pos[0], self.ribbon_pos[1], count=1)

        overlay_bgra(
            frame,
            self.spr_ribbon,
            self.ribbon_pos[0],
            self.ribbon_pos[1],
            scale=1.06 + 0.06 * ratio if self.ribbon_grabbed else 1.0,
            angle_deg=dx_pull * 0.12,
        )

        # Pull threshold reached -> untie ribbon!
        if pull_dist > config.RIBBON_PULL_PX:
            norm = max(1.0, pull_dist)
            self.ribbon_flying = True
            self.ribbon_fly_vel = [dx_pull / norm * 680.0, dy_pull / norm * 420.0 - 280.0]
            self.box_recoil = 1.0
            self.sound.play("ribbon")
            self.particles.spawn_spark(self.ribbon_pos[0], self.ribbon_pos[1], count=26)
            self.state = State.LID_LIFT
            self.state_time = 0.0
            return

        # Guide ring & instruction
        if pull_dist > 15:
            draw_progress_bar(frame, config.CANVAS_WIDTH // 2, 1135, 320, 20, ratio, "pull ribbon")
        else:
            hint = make_text_badge("pull the ribbon to untie", font_size=20, text_rgb=(255, 250, 242))
            overlay_bgra(frame, hint, config.CANVAS_WIDTH // 2, 1150)

    def _handle_lid_lift(self, frame: np.ndarray, tracking: TrackingResult, dt: float) -> None:
        base_x, base_y = config.BOX_CENTER_X, config.BOX_CENTER_Y + 22
        rest_lid_y = config.BOX_CENTER_Y - 118

        hand = tracking.hand
        if hand.detected and hand.pinch_xy is not None and hand.is_pinching:
            px, py = hand.pinch_xy
            if not self.lid_grabbed and self._dist((px, py), (self.lid_pos[0], self.lid_pos[1])) < 165:
                self.lid_grabbed = True
            if self.lid_grabbed:
                self.lid_pos[0] = base_x + (px - base_x) * 0.30
                self.lid_pos[1] = min(rest_lid_y + 12, py)
        else:
            self.lid_grabbed = False

        if not self.lid_grabbed:
            self.lid_pos[0] += (base_x - self.lid_pos[0]) * min(1.0, dt * 7.0)
            self.lid_pos[1] += (rest_lid_y - self.lid_pos[1]) * min(1.0, dt * 7.0)

        lift_px = max(0.0, rest_lid_y - self.lid_pos[1])
        ratio = min(1.0, lift_px / config.LID_LIFT_PX)

        # Squash & anticipation bounce when ribbon snaps off or while lifting
        recoil_dip = math.sin(self.box_recoil * math.pi) * 14.0 if self.box_recoil > 0 else 0.0
        box_scale = 1.0 - 0.025 * ratio + 0.03 * math.sin(self.box_recoil * math.pi)

        # Render warm golden light beam rising out of the box as the lid lifts!
        if ratio > 0.04:
            draw_inner_glow_beam(frame, base_x, base_y - 98 + recoil_dip, intensity=ratio, spread=205.0, height=340.0)
            if random.random() < 0.25 + 0.45 * ratio:
                self.particles.spawn_spark(
                    base_x + random.uniform(-90, 90),
                    base_y - 102 + recoil_dip,
                    count=1,
                )

        overlay_bgra(frame, self.spr_box_base, base_x, base_y + recoil_dip, scale=box_scale)

        lid_tilt = max(-16.0, min(16.0, (self.lid_pos[0] - base_x) * 0.16))
        overlay_bgra(
            frame,
            self.spr_box_lid,
            self.lid_pos[0],
            self.lid_pos[1] + recoil_dip * 0.5,
            scale=1.04 + 0.05 * ratio if self.lid_grabbed else 1.0,
            angle_deg=lid_tilt,
        )

        # Upward lift threshold reached -> pop lid + confetti + snow + launch 3 gifts & voucher!
        if lift_px > config.LID_LIFT_PX:
            self.lid_popped = True
            self.lid_vel = [random.uniform(-160, 160), -860.0]
            self.lid_spin = random.choice([-1.0, 1.0]) * random.uniform(150.0, 230.0)
            self.box_glow_flash = 1.0
            self.sound.play("pop")
            self.particles.spawn_confetti(base_x, self.lid_pos[1], count=135, speed=610.0)
            self.particles.start_snow(count=95)
            self._launch_floating_gifts()
            self.state = State.EXPLORE
            self.state_time = 0.0
            return

        draw_progress_bar(frame, config.CANVAS_WIDTH // 2, 1135, 320, 20, ratio, "lift the lid")

    def _handle_explore(self, frame: np.ndarray, tracking: TrackingResult, dt: float) -> None:
        """Spawn mystery gifts one after another with NO bottom status bar."""
        gid = self.gift_sequence[self.gift_index]
        hand = tracking.hand

        # Unwrapped floating mystery box (or directly show voucher for scratching)
        if not self.gift_unwrapped and gid != "voucher":
            self._handle_single_floating_gift(frame, tracking, dt, gid)
            return

        # Voucher goes straight to the gleaming floating scratch-off card
        if gid == "voucher" and not self.gift_unwrapped:
            self.gift_unwrapped = True
            self.active_gift = "voucher"
            self.opened_gifts.add("voucher")

        # Active gift interaction
        if gid == "hat":
            self._gift_santa_hat(frame, tracking, dt)
        elif gid == "wand":
            self._gift_sparkler_wand(frame, tracking)
        elif gid == "voucher":
            self._gift_voucher(frame, tracking)
        elif gid == "date":
            self._gift_date_invite(frame, tracking, dt)

        # Clean single floating next pill for Wand & Voucher (never shown on Date finale)
        if gid in ("wand", "voucher"):
            nx, ny = self.next_pill_pos
            next_pill = make_pill_sprite(
                "next →", 156, 48, (255, 250, 244, 222), (210, 195, 175, 140), text_rgb=(42, 32, 28), font_size=19
            )
            overlay_bgra(frame, next_pill, nx, ny)
            probe = hand.pinch_xy if (hand.detected and hand.is_pinching) else hand.index_xy
            if probe is not None and (self.elapsed - self.last_tab_switch_t) > 0.65:
                if abs(probe[0] - nx) < 86 and abs(probe[1] - ny) < 30:
                    self.last_tab_switch_t = self.elapsed
                    self._spawn_next_gift()

    def _handle_single_floating_gift(
        self, frame: np.ndarray, tracking: TrackingResult, dt: float, gid: str
    ) -> None:
        """Render one floating mystery gift box that you pinch & pull to pop open."""
        self.float_spawn_t += dt
        ax, ay = float(config.CANVAS_WIDTH // 2), 825.0
        bob_y = math.sin(self.elapsed * 2.2) * 10.0
        sway_deg = math.sin(self.elapsed * 1.5) * 4.0
        target_x, target_y = ax, ay + bob_y

        hand = tracking.hand
        hovered = False
        if hand.detected and hand.pinch_xy is not None:
            px, py = hand.pinch_xy
            if self._dist((px, py), (self.spawn_pos[0], self.spawn_pos[1])) < 145:
                hovered = True
            if hand.is_pinching:
                if not self.spawn_grabbed and hovered:
                    self.spawn_grabbed = True
                    self.sound.play("button", volume=0.4)
                if self.spawn_grabbed:
                    self.spawn_pos[0] = px
                    self.spawn_pos[1] = py
            else:
                self.spawn_grabbed = False
        else:
            self.spawn_grabbed = False

        if not self.spawn_grabbed:
            spring = min(1.0, dt * (6.5 if self.float_spawn_t < 0.7 else 9.0))
            self.spawn_pos[0] += (target_x - self.spawn_pos[0]) * spring
            self.spawn_pos[1] += (target_y - self.spawn_pos[1]) * spring

        gx, gy = self.spawn_pos
        pull_d = self._dist((gx, gy), (ax, ay))
        pull_ratio = min(1.0, pull_d / 58.0)

        if self.spawn_grabbed and pull_d > 58.0:
            self.spawn_grabbed = False
            self.gift_unwrapped = True
            self.active_gift = gid
            self.opened_gifts.add(gid)
            self.last_tab_switch_t = self.elapsed
            self._spawn_mini_lid_pop(gx, gy)
            self.box_glow_flash = 0.85
            self.sound.play("pop")
            self.particles.spawn_confetti(gx, gy, count=78, speed=520.0)
            self.particles.spawn_spark(gx, gy, count=26)
            return

        # Extra golden glow for the FINAL Gift (Movie Date)
        is_finale = gid == "date"
        if is_finale:
            pulse = 0.25 + 0.14 * math.sin(self.elapsed * 3.8)
            draw_inner_glow_beam(frame, gx, gy + 10, intensity=pulse, spread=165.0, height=230.0)

        if self.spawn_grabbed:
            wobble = math.sin(self.elapsed * 34.0) * 9.0 * pull_ratio
            draw_tension_line(frame, (ax, ay), (gx, gy), pull_ratio)
            draw_inner_glow_beam(frame, gx, gy, intensity=0.55 * pull_ratio, spread=120.0, height=190.0)
            scale_boost = 1.08 + 0.10 * pull_ratio
            angle = sway_deg + wobble
        elif hovered:
            scale_boost = 1.06
            angle = sway_deg
        else:
            scale_boost = 1.0
            angle = sway_deg

        s = 0.68 * scale_boost
        overlay_bgra(frame, self.spr_box_base, gx, gy + 18 * scale_boost, scale=s, angle_deg=angle)
        lid_lift = 14.0 * scale_boost if self.spawn_grabbed else 0.0
        overlay_bgra(frame, self.spr_box_lid, gx, gy - (72 + lid_lift) * scale_boost, scale=s, angle_deg=angle)
        overlay_bgra(frame, self.spr_ribbon, gx, gy + 6 * scale_boost, scale=s * 0.96, angle_deg=angle)

        badge_map = {
            "hat": "01",
            "wand": "02",
            "date": "for you",
        }
        badge = make_text_badge(
            badge_map.get(gid, ""),
            font_size=18,
            text_rgb=(255, 248, 236),
        )
        overlay_bgra(frame, badge, gx, gy + 135)

        hint = make_text_badge(
            "pinch & pull to open",
            font_size=19,
            text_rgb=(255, 250, 242),
        )
        overlay_bgra(frame, hint, config.CANVAS_WIDTH // 2, 1135)

    def _gift_santa_hat(self, frame: np.ndarray, tracking: TrackingResult, dt: float) -> None:
        if self.hat_worn:
            self.hat_next_timer += dt
            msg = make_text_badge(
                "looks good on you",
                font_size=22,
                text_rgb=(255, 250, 242),
            )
            overlay_bgra(frame, msg, config.CANVAS_WIDTH // 2, 1090)
            if self.hat_next_timer >= 1.35:
                self._spawn_next_gift()
            return

        bob = math.sin(self.elapsed * 2.5) * 8.0
        hand = tracking.hand
        if hand.detected and hand.pinch_xy is not None and hand.is_pinching:
            px, py = hand.pinch_xy
            if not self.hat_grabbed and self._dist((px, py), (self.hat_pos[0], self.hat_pos[1])) < 190:
                self.hat_grabbed = True
            if self.hat_grabbed:
                self.hat_pos[0] = px
                self.hat_pos[1] = py
                # Auto-snap immediately when near forehead — no finicky release!
                if tracking.face.detected and tracking.face.forehead_xy is not None:
                    if self._dist((self.hat_pos[0], self.hat_pos[1]), tracking.face.forehead_xy) < config.HAT_SNAP_RADIUS_PX:
                        self.hat_grabbed = False
                        self.hat_worn = True
                        self.sound.play("snap")
                        self.particles.spawn_spark(tracking.face.forehead_xy[0], tracking.face.forehead_xy[1], count=24)
                        return
        elif self.hat_grabbed:
            self.hat_grabbed = False
            if self.hat_pos[1] < 540 or (
                tracking.face.detected
                and tracking.face.forehead_xy is not None
                and self._dist((self.hat_pos[0], self.hat_pos[1]), tracking.face.forehead_xy) < config.HAT_SNAP_RADIUS_PX + 40
            ):
                self.hat_worn = True
                self.sound.play("snap")
                if tracking.face.forehead_xy is not None:
                    self.particles.spawn_spark(tracking.face.forehead_xy[0], tracking.face.forehead_xy[1], count=24)
                return

        # Snap instantly while hovering near forehead even before release? No, prompt says release near forehead.
        if not self.hat_grabbed:
            self.hat_pos[0] += (config.CANVAS_WIDTH // 2 - self.hat_pos[0]) * min(1.0, dt * 6.0)
            self.hat_pos[1] += ((820.0 + bob) - self.hat_pos[1]) * min(1.0, dt * 6.0)

        overlay_bgra(frame, self.spr_hat, self.hat_pos[0], self.hat_pos[1], scale=0.82 if self.hat_grabbed else 0.74)
        hint = make_text_badge("drag onto your head", font_size=19, text_rgb=(255, 250, 242))
        overlay_bgra(frame, hint, config.CANVAS_WIDTH // 2, 1090)

    def _gift_sparkler_wand(self, frame: np.ndarray, tracking: TrackingResult) -> None:
        hand = tracking.hand
        if hand.detected and hand.index_xy is not None:
            ix, iy = hand.index_xy
            # Draw sleek handheld sparkler wand stick angled from below-right up to fingertip
            wx0, wy0 = int(ix + 38), int(iy + 128)
            wx1, wy1 = int(ix), int(iy)
            cv2.line(frame, (wx0, wy0), (wx1, wy1), (42, 38, 52), 9, cv2.LINE_AA)
            cv2.line(frame, (wx0, wy0), (wx1, wy1), (95, 200, 245), 3, cv2.LINE_AA)

            # Avoid drawing when hovering directly over the NEXT GIFT pill
            if iy < 1075:
                self.sparkler_points.append((ix, iy, self.elapsed))
                if len(self.sparkler_points) > config.SPARKLER_MAX_POINTS:
                    self.sparkler_points.pop(0)
                self.particles.spawn_spark(ix, iy, count=4)
                if (self.elapsed - self.last_spark_sfx_t) > 0.36:
                    self.last_spark_sfx_t = self.elapsed
                    self.sound.play("sparkle", volume=0.18)

            # Flickering incandescent starburst flare at the sparkler tip!
            flicker = 0.85 + 0.30 * math.sin(self.elapsed * 42.0) + random.uniform(-0.12, 0.12)
            flare = np.zeros_like(frame)
            tip = (wx1, wy1)
            cv2.circle(flare, tip, int(28 * flicker), (55, 165, 255), -1, cv2.LINE_AA)
            cv2.circle(flare, tip, int(14 * flicker), (145, 230, 255), -1, cv2.LINE_AA)
            rot = self.elapsed * 2.4
            for k in range(8):
                ang = rot + k * (math.pi / 4.0)
                ray_len = (52 if k % 2 == 0 else 30) * flicker
                rx = int(wx1 + math.cos(ang) * ray_len)
                ry = int(wy1 + math.sin(ang) * ray_len)
                cv2.line(flare, tip, (rx, ry), (120, 225, 255), 3 if k % 2 == 0 else 2, cv2.LINE_AA)
            flare = cv2.GaussianBlur(flare, (0, 0), sigmaX=4, sigmaY=4)
            cv2.addWeighted(frame, 1.0, flare, 0.95, 0, frame)
            cv2.circle(frame, tip, max(4, int(7 * flicker)), (255, 255, 255), -1, cv2.LINE_AA)

        hint = make_text_badge(
            "draw with your finger",
            font_size=19,
            text_rgb=(255, 250, 242),
        )
        overlay_bgra(frame, hint, config.CANVAS_WIDTH // 2, 1072)

    def _render_sparkler_trail(self, frame: np.ndarray) -> None:
        if not self.sparkler_points:
            return
        now = self.elapsed
        self.sparkler_points = [
            pt for pt in self.sparkler_points if (now - pt[2]) <= config.SPARKLER_FADE_SECONDS
        ]
        if len(self.sparkler_points) < 2:
            return

        # Realistic 3-layer light-painting bloom: amber outer -> golden mid -> white-hot core
        outer_glow = np.zeros_like(frame)
        mid_glow = np.zeros_like(frame)
        for i in range(1, len(self.sparkler_points)):
            x0, y0, _ = self.sparkler_points[i - 1]
            x1, y1, t1 = self.sparkler_points[i]
            if math.hypot(x1 - x0, y1 - y0) > 125:
                continue
            age = now - t1
            alpha = max(0.0, 1.0 - age / config.SPARKLER_FADE_SECONDS)
            a_curve = alpha ** 1.15
            p0 = (int(x0), int(y0))
            p1 = (int(x1), int(y1))
            col_amber = (int(35 * a_curve), int(140 * a_curve), int(255 * a_curve))
            col_gold = (int(115 * a_curve), int(225 * a_curve), int(255 * a_curve))
            col_core = (int(245 * a_curve), int(252 * a_curve), int(255 * a_curve))
            cv2.line(outer_glow, p0, p1, col_amber, max(2, int(20 * a_curve)), cv2.LINE_AA)
            cv2.line(mid_glow, p0, p1, col_gold, max(1, int(9 * a_curve)), cv2.LINE_AA)
            cv2.line(frame, p0, p1, col_core, max(1, int(3.5 * a_curve)), cv2.LINE_AA)

        outer_blur = cv2.GaussianBlur(outer_glow, (0, 0), sigmaX=11)
        mid_blur = cv2.GaussianBlur(mid_glow, (0, 0), sigmaX=4)
        cv2.addWeighted(frame, 1.0, outer_blur, 0.78, 0, frame)
        cv2.addWeighted(frame, 1.0, mid_blur, 0.85, 0, frame)

    def _gift_voucher(self, frame: np.ndarray, tracking: TrackingResult) -> None:
        cx, cy = config.VOUCHER_CENTER
        x0 = cx - config.VOUCHER_WIDTH // 2
        y0 = cy - config.VOUCHER_HEIGHT // 2

        # Draw revealed voucher underneath
        overlay_bgra(frame, self.voucher_underlay, cx, cy)

        # Erase circular area in contiguous alpha mask under index fingertip
        hand = tracking.hand
        if hand.detected and hand.index_xy is not None:
            ix, iy = hand.index_xy
            lx = int(ix - x0)
            ly = int(iy - y0)
            if 0 <= lx < config.VOUCHER_WIDTH and 0 <= ly < config.VOUCHER_HEIGHT:
                if self.last_scratch_pt is not None:
                    cv2.line(
                        self.foil_alpha,
                        self.last_scratch_pt,
                        (lx, ly),
                        0,
                        thickness=config.SCRATCH_BRUSH_RADIUS * 2,
                        lineType=cv2.LINE_AA,
                    )
                cv2.circle(self.foil_alpha, (lx, ly), config.SCRATCH_BRUSH_RADIUS, 0, -1)
                self.foil_live[:, :, 3] = self.foil_alpha
                self.last_scratch_pt = (lx, ly)
                self.particles.spawn_spark(ix, iy, count=2)
                if self.voucher_scratched_pct < 0.99:
                    remaining_px = int(np.count_nonzero(self.foil_alpha > 0))
                    cleared_px = max(0, self.foil_opaque_total - remaining_px)
                    self.voucher_scratched_pct = min(1.0, cleared_px / self.foil_opaque_total)
            else:
                self.last_scratch_pt = None
        else:
            self.last_scratch_pt = None

        # Overlay remaining scratch-off foil
        overlay_bgra(frame, self.foil_live, cx, cy)

        pct = int(self.voucher_scratched_pct * 100)
        hint_text = "scratch to reveal" if pct < 45 else f"{pct}% revealed"
        hint = make_text_badge(hint_text, font_size=19, text_rgb=(255, 250, 242))
        overlay_bgra(frame, hint, config.CANVAS_WIDTH // 2, 1068)

    def _gift_date_invite(self, frame: np.ndarray, tracking: TrackingResult, dt: float) -> None:
        cx = config.CANVAS_WIDTH // 2
        card_y = 835

        overlay_bgra(frame, self.date_card, cx, card_y)

        # Smoothly glide runaway NO button toward its target
        self.no_pos[0] += (self.no_target[0] - self.no_pos[0]) * min(1.0, dt * 16.0)
        self.no_pos[1] += (self.no_target[1] - self.no_pos[1]) * min(1.0, dt * 16.0)

        hand = tracking.hand
        probe = hand.index_xy
        if probe is not None:
            # Runaway NO button check
            if self._dist(probe, (self.no_pos[0], self.no_pos[1])) < config.NO_REPEL_RADIUS_PX:
                if (self.elapsed - self.no_last_dodge_t) > 0.16:
                    self.no_last_dodge_t = self.elapsed
                    for _ in range(18):
                        nx = random.uniform(115, config.CANVAS_WIDTH - 115)
                        ny = random.uniform(680, 995)
                        if (
                            self._dist((nx, ny), probe) > config.NO_REPEL_RADIUS_PX * 1.65
                            and self._dist((nx, ny), self.yes_pos) > 175
                        ):
                            self.no_target = [nx, ny]
                            break
                    self.sound.play("button", volume=0.45)

            # Tapping / pinching YES button
            if self._dist(probe, self.yes_pos) < 88:
                if hand.just_pinched or hand.is_pinching or self._dist(probe, self.yes_pos) < 58:
                    self.sound.play("confirm")
                    self.particles.spawn_confetti(cx, 780, count=165, speed=640.0)
                    self.state = State.CONFIRMED
                    self.state_time = 0.0
                    return

        overlay_bgra(frame, self.btn_yes, self.yes_pos[0], self.yes_pos[1])
        overlay_bgra(frame, self.btn_no, self.no_pos[0], self.no_pos[1])

    def _handle_confirmed(self, frame: np.ndarray, tracking: TrackingResult, dt: float) -> None:
        # Periodically burst extra celebratory confetti
        if int((self.state_time - dt) / 2.8) != int(self.state_time / 2.8):
            self.particles.spawn_confetti(random.uniform(180, 540), 680, count=48, speed=460.0)

        pulse = 1.0 + 0.025 * math.sin(self.elapsed * 4.5)
        overlay_bgra(frame, self.confirmed_ticket, config.CANVAS_WIDTH // 2, 875, scale=pulse)

        hint = make_text_badge(
            "R to replay",
            font_size=17,
            text_rgb=(255, 250, 242),
        )
        overlay_bgra(frame, hint, config.CANVAS_WIDTH // 2, 1140)

    def run(self) -> None:
        """Open the webcam and run the interactive AR loop."""
        cap = cv2.VideoCapture(config.CAMERA_INDEX)
        if not cap.isOpened():
            raise RuntimeError(
                f"Could not open webcam (index {config.CAMERA_INDEX}). "
                "Check macOS Camera permissions for your terminal/IDE."
            )

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, config.TARGET_FPS)

        win_name = "Secret Santa AR Gift"
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win_name, 540, 960)

        prev_t = time.monotonic()
        print("[app] Running! Hotkeys: L=landmarks | R=reset | SPACE=next | C=clear | Q/ESC=quit")

        try:
            while True:
                ok, raw = cap.read()
                if not ok:
                    time.sleep(0.01)
                    continue

                now = time.monotonic()
                dt = max(0.001, min(now - prev_t, 0.1))
                prev_t = now
                self.fps_ema = 0.9 * self.fps_ema + 0.1 * (1.0 / dt)

                canvas = crop_to_vertical_canvas(raw, config.CANVAS_WIDTH, config.CANVAS_HEIGHT)
                tracking = self.tracker.process(canvas)
                canvas = self.update_and_render(canvas, tracking, dt)

                cv2.imshow(win_name, canvas)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
                elif key in (ord("l"), ord("L")):
                    self.show_landmarks = not self.show_landmarks
                elif key in (ord("r"), ord("R")):
                    self.reset()
                elif key == 32:  # SPACE
                    self.advance_state()
                elif key in (ord("c"), ord("C")):
                    self.clear_sparkler()
        finally:
            cap.release()
            cv2.destroyAllWindows()
            self.tracker.close()
            self.sound.close()


if __name__ == "__main__":
    SecretSantaARApp().run()
