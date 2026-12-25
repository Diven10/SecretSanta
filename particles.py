"""Real-time particle engine: falling snow, confetti bursts, and sparkler trails."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Particle:
    x: float
    y: float
    vx: float
    vy: float
    size: float
    color_bgr: tuple[int, int, int]
    alpha: float
    life: float
    max_life: float
    gravity: float
    drag: float
    kind: str  # "confetti", "shard", "spark", "snow"
    angle: float = 0.0
    spin: float = 0.0


class ParticleSystem:
    """Manages ambient snow and transient burst/trail particles."""

    CONFETTI_COLORS_BGR = [
        (95, 215, 255),   # gold
        (72, 48, 235),    # crimson
        (195, 242, 95),   # mint
        (160, 118, 255),  # rose
        (255, 230, 102),  # ice cyan
        (240, 248, 255),  # snow white
    ]

    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        self.particles: list[Particle] = []
        self.snowflakes: list[Particle] = []
        self.snow_active = False

    def start_snow(self, count: int = 85) -> None:
        """Activate gentle ambient falling snow across the vertical canvas."""
        if self.snow_active:
            return
        self.snow_active = True
        self.snowflakes.clear()
        for _ in range(count):
            self.snowflakes.append(self._make_snowflake(random_y=True))

    def _make_snowflake(self, random_y: bool = False) -> Particle:
        size = random.uniform(2.0, 5.5)
        return Particle(
            x=random.uniform(0, self.width),
            y=random.uniform(-self.height * 0.2, self.height) if random_y else random.uniform(-40, -5),
            vx=random.uniform(-18, 18),
            vy=random.uniform(42, 115),
            size=size,
            color_bgr=(255, 252, 245),
            alpha=random.uniform(0.35, 0.88),
            life=1.0,
            max_life=1.0,
            gravity=0.0,
            drag=1.0,
            kind="snow",
            angle=random.uniform(0, math.tau),
            spin=random.uniform(0.8, 2.2),
        )

    def spawn_confetti(self, x: float, y: float, count: int = 90, speed: float = 520.0) -> None:
        """Burst celebratory confetti with gravity, drag, and tumbling spin."""
        for _ in range(count):
            ang = random.uniform(-math.pi * 0.92, -math.pi * 0.08)
            if random.random() < 0.35:
                ang = random.uniform(0, math.tau)
            mag = random.uniform(speed * 0.35, speed)
            self.particles.append(
                Particle(
                    x=x + random.uniform(-18, 18),
                    y=y + random.uniform(-12, 12),
                    vx=math.cos(ang) * mag,
                    vy=math.sin(ang) * mag - random.uniform(60, 180),
                    size=random.uniform(6.0, 13.0),
                    color_bgr=random.choice(self.CONFETTI_COLORS_BGR),
                    alpha=1.0,
                    life=random.uniform(1.8, 3.2),
                    max_life=3.2,
                    gravity=640.0,
                    drag=0.985,
                    kind="confetti",
                    angle=random.uniform(0, math.tau),
                    spin=random.uniform(-8.5, 8.5),
                )
            )

    def spawn_shatter(self, x: float, y: float, count: int = 38) -> None:
        """Spawn metallic gold & ice shards when unlocking the padlock."""
        palette = [(80, 210, 255), (140, 238, 255), (210, 225, 240), (255, 255, 255)]
        for _ in range(count):
            ang = random.uniform(0, math.tau)
            mag = random.uniform(140, 440)
            life = random.uniform(0.65, 1.35)
            self.particles.append(
                Particle(
                    x=x,
                    y=y,
                    vx=math.cos(ang) * mag,
                    vy=math.sin(ang) * mag - 90.0,
                    size=random.uniform(5.0, 12.0),
                    color_bgr=random.choice(palette),
                    alpha=1.0,
                    life=life,
                    max_life=life,
                    gravity=720.0,
                    drag=0.97,
                    kind="shard",
                    angle=random.uniform(0, math.tau),
                    spin=random.uniform(-12.0, 12.0),
                )
            )

    def spawn_spark(self, x: float, y: float, count: int = 3) -> None:
        """Spawn tiny fading golden sparkles along the magic wand trail."""
        palette = [(110, 230, 255), (160, 245, 255), (255, 235, 150), (255, 255, 255)]
        for _ in range(count):
            ang = random.uniform(0, math.tau)
            mag = random.uniform(18, 95)
            life = random.uniform(0.35, 0.90)
            self.particles.append(
                Particle(
                    x=x + random.uniform(-4, 4),
                    y=y + random.uniform(-4, 4),
                    vx=math.cos(ang) * mag,
                    vy=math.sin(ang) * mag - 25.0,
                    size=random.uniform(2.0, 5.0),
                    color_bgr=random.choice(palette),
                    alpha=1.0,
                    life=life,
                    max_life=life,
                    gravity=120.0,
                    drag=0.95,
                    kind="spark",
                )
            )

    def update(self, dt: float) -> None:
        """Advance all active particles and snowflakes."""
        dt = max(0.0, min(dt, 0.08))

        if self.snow_active:
            for flake in self.snowflakes:
                flake.angle += flake.spin * dt
                flake.x += (flake.vx + math.sin(flake.angle) * 18.0) * dt
                flake.y += flake.vy * dt
                if flake.y > self.height + 16 or flake.x < -20 or flake.x > self.width + 20:
                    new_flake = self._make_snowflake(random_y=False)
                    flake.x = new_flake.x
                    flake.y = new_flake.y
                    flake.vx = new_flake.vx
                    flake.vy = new_flake.vy

        alive: list[Particle] = []
        for p in self.particles:
            p.life -= dt
            if p.life <= 0:
                continue
            p.vy += p.gravity * dt
            drag_pow = p.drag ** (dt * 60.0)
            p.vx *= drag_pow
            p.vy *= drag_pow
            p.x += p.vx * dt
            p.y += p.vy * dt
            p.angle += p.spin * dt
            p.alpha = max(0.0, min(1.0, p.life / p.max_life))
            alive.append(p)
        self.particles = alive

    def render(self, frame_bgr: np.ndarray) -> None:
        """Draw snow and particles onto frame_bgr in-place."""
        # Ambient snow
        if self.snow_active:
            overlay = frame_bgr.copy()
            for flake in self.snowflakes:
                cv2.circle(
                    overlay,
                    (int(flake.x), int(flake.y)),
                    max(1, int(flake.size)),
                    flake.color_bgr,
                    -1,
                    cv2.LINE_AA,
                )
            cv2.addWeighted(overlay, 0.62, frame_bgr, 0.38, 0, frame_bgr)

        # Transient particles
        for p in self.particles:
            ix, iy = int(p.x), int(p.y)
            if ix < -30 or ix > self.width + 30 or iy < -30 or iy > self.height + 30:
                continue
            fade_col = (
                int(p.color_bgr[0] * (0.4 + 0.6 * p.alpha)),
                int(p.color_bgr[1] * (0.4 + 0.6 * p.alpha)),
                int(p.color_bgr[2] * (0.4 + 0.6 * p.alpha)),
            )
            if p.kind == "confetti":
                hw = p.size * 0.65
                hh = p.size * 0.36 * max(0.25, abs(math.cos(p.angle * 1.4)))
                c, s = math.cos(p.angle), math.sin(p.angle)
                corners = np.array(
                    [
                        [ix + (-hw * c + hh * s), iy + (-hw * s - hh * c)],
                        [ix + (hw * c + hh * s), iy + (hw * s - hh * c)],
                        [ix + (hw * c - hh * s), iy + (hw * s + hh * c)],
                        [ix + (-hw * c - hh * s), iy + (-hw * s + hh * c)],
                    ],
                    dtype=np.int32,
                )
                cv2.fillConvexPoly(frame_bgr, corners, fade_col, lineType=cv2.LINE_AA)
            elif p.kind == "shard":
                rad = max(2, int(p.size * p.alpha))
                c, s = math.cos(p.angle), math.sin(p.angle)
                tri = np.array(
                    [
                        [ix + int(rad * c), iy + int(rad * s)],
                        [ix + int(-rad * 0.7 * c - rad * 0.6 * s), iy + int(-rad * 0.7 * s + rad * 0.6 * c)],
                        [ix + int(-rad * 0.5 * c + rad * 0.7 * s), iy + int(-rad * 0.5 * s - rad * 0.7 * c)],
                    ],
                    dtype=np.int32,
                )
                cv2.fillConvexPoly(frame_bgr, tri, fade_col, lineType=cv2.LINE_AA)
            else:  # spark
                rad = max(1, int(p.size * p.alpha))
                cv2.circle(frame_bgr, (ix, iy), rad, fade_col, -1, cv2.LINE_AA)
                if rad >= 2:
                    cv2.circle(frame_bgr, (ix, iy), rad + 2, (255, 245, 210), 1, cv2.LINE_AA)

    def clear_all(self) -> None:
        self.particles.clear()
        self.snowflakes.clear()
        self.snow_active = False
