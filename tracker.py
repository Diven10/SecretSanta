"""MediaPipe Tasks API wrapper for FaceLandmarker & HandLandmarker (VIDEO mode)."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np

import config

# Standard MediaPipe hand skeleton bone connections for the `L` proof-shot overlay
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]

# Key face contour indices for a clean, lightweight tech-mesh overlay
FACE_OVAL_INDICES = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
    397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109, 10,
]


@dataclass
class FaceState:
    detected: bool = False
    smile_score: float = 0.0
    forehead_xy: Optional[tuple[float, float]] = None
    head_width: float = 180.0
    head_roll_deg: float = 0.0
    raw_landmarks: list[tuple[int, int]] = field(default_factory=list)


@dataclass
class HandState:
    detected: bool = False
    index_xy: Optional[tuple[float, float]] = None
    pinch_xy: Optional[tuple[float, float]] = None
    pinch_dist: float = 999.0
    is_pinching: bool = False
    just_pinched: bool = False
    just_released: bool = False
    raw_landmarks: list[tuple[int, int]] = field(default_factory=list)


@dataclass
class TrackingResult:
    face: FaceState
    hand: HandState


class _EMASmoother2D:
    """Exponential moving average smoother for 2D coordinates."""

    def __init__(self, alpha: float) -> None:
        self.alpha = alpha
        self.value: Optional[tuple[float, float]] = None

    def update(self, x: float, y: float) -> tuple[float, float]:
        if self.value is None:
            self.value = (x, y)
        else:
            vx, vy = self.value
            a = self.alpha
            self.value = (a * x + (1.0 - a) * vx, a * y + (1.0 - a) * vy)
        return self.value

    def reset(self) -> None:
        self.value = None


class VisionTracker:
    """Tracks smile, forehead pose, and smoothed hand pinch gestures."""

    def __init__(
        self,
        face_model_path: Path,
        hand_model_path: Path,
        ema_alpha: float = config.EMA_ALPHA,
        pinch_grab_px: float = config.PINCH_GRAB_PX,
        pinch_release_px: float = config.PINCH_RELEASE_PX,
    ) -> None:
        BaseOptions = mp.tasks.BaseOptions
        VisionRunningMode = mp.tasks.vision.RunningMode
        FaceLandmarker = mp.tasks.vision.FaceLandmarker
        FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
        HandLandmarker = mp.tasks.vision.HandLandmarker
        HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions

        face_opts = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(face_model_path)),
            running_mode=VisionRunningMode.VIDEO,
            num_faces=1,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=False,
            min_face_detection_confidence=0.45,
            min_face_presence_confidence=0.45,
            min_tracking_confidence=0.45,
        )
        hand_opts = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(hand_model_path)),
            running_mode=VisionRunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.50,
            min_hand_presence_confidence=0.45,
            min_tracking_confidence=0.45,
        )

        self._face_landmarker = FaceLandmarker.create_from_options(face_opts)
        self._hand_landmarker = HandLandmarker.create_from_options(hand_opts)

        self._pinch_grab_px = pinch_grab_px
        self._pinch_release_px = pinch_release_px
        self._is_pinching = False

        self._index_smoother = _EMASmoother2D(ema_alpha)
        self._pinch_smoother = _EMASmoother2D(ema_alpha)
        self._forehead_smoother = _EMASmoother2D(0.32)
        self._head_width_ema: Optional[float] = None
        self._head_roll_ema: Optional[float] = None

        self._t0 = time.monotonic()
        self._last_ts_ms = -1

    def _next_timestamp_ms(self) -> int:
        ts = int((time.monotonic() - self._t0) * 1000.0)
        if ts <= self._last_ts_ms:
            ts = self._last_ts_ms + 1
        self._last_ts_ms = ts
        return ts

    def process(self, frame_bgr: np.ndarray) -> TrackingResult:
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts_ms = self._next_timestamp_ms()

        face_state = self._process_face(mp_image, ts_ms, w, h)
        hand_state = self._process_hand(mp_image, ts_ms, w, h)
        return TrackingResult(face=face_state, hand=hand_state)

    def _process_face(self, mp_image: mp.Image, ts_ms: int, w: int, h: int) -> FaceState:
        res = self._face_landmarker.detect_for_video(mp_image, ts_ms)
        if not res.face_landmarks:
            return FaceState()

        lm = res.face_landmarks[0]
        raw_pts = [(int(p.x * w), int(p.y * h)) for p in lm]

        # Smile score from blendshapes
        smile_left = 0.0
        smile_right = 0.0
        if res.face_blendshapes:
            for cat in res.face_blendshapes[0]:
                if cat.category_name == "mouthSmileLeft":
                    smile_left = float(cat.score)
                elif cat.category_name == "mouthSmileRight":
                    smile_right = float(cat.score)
        smile_score = 0.5 * (smile_left + smile_right)

        # Forehead anchor (Landmark 10) & outer temples (234, 454)
        left_eye = lm[33]
        right_eye = lm[263]
        forehead = lm[10]
        temple_l = lm[234]
        temple_r = lm[454]

        dx_eye = (right_eye.x - left_eye.x) * w
        dy_eye = (right_eye.y - left_eye.y) * h
        roll_deg = math.degrees(math.atan2(dy_eye, max(1e-5, dx_eye)))

        raw_head_w = math.hypot((temple_r.x - temple_l.x) * w, (temple_r.y - temple_l.y) * h)
        # Slightly shift anchor upward along the head normal so the hat brim sits above eyebrows
        up_x = math.sin(math.radians(roll_deg))
        up_y = -math.cos(math.radians(roll_deg))
        anchor_x = forehead.x * w + up_x * (raw_head_w * 0.14)
        anchor_y = forehead.y * h + up_y * (raw_head_w * 0.14)

        fx, fy = self._forehead_smoother.update(anchor_x, anchor_y)
        if self._head_width_ema is None:
            self._head_width_ema = raw_head_w
            self._head_roll_ema = roll_deg
        else:
            self._head_width_ema = 0.30 * raw_head_w + 0.70 * self._head_width_ema
            self._head_roll_ema = 0.30 * roll_deg + 0.70 * self._head_roll_ema

        return FaceState(
            detected=True,
            smile_score=smile_score,
            forehead_xy=(fx, fy),
            head_width=self._head_width_ema,
            head_roll_deg=self._head_roll_ema,
            raw_landmarks=raw_pts,
        )

    def _process_hand(self, mp_image: mp.Image, ts_ms: int, w: int, h: int) -> HandState:
        res = self._hand_landmarker.detect_for_video(mp_image, ts_ms)
        if not res.hand_landmarks:
            was_pinching = self._is_pinching
            self._is_pinching = False
            self._index_smoother.reset()
            self._pinch_smoother.reset()
            return HandState(just_released=was_pinching)

        lm = res.hand_landmarks[0]
        raw_pts = [(int(p.x * w), int(p.y * h)) for p in lm]

        thumb = lm[4]
        index = lm[8]
        tx, ty = thumb.x * w, thumb.y * h
        ix, iy = index.x * w, index.y * h

        pinch_dist = math.hypot(ix - tx, iy - ty)
        mid_x, mid_y = 0.5 * (tx + ix), 0.5 * (ty + iy)

        smooth_idx = self._index_smoother.update(ix, iy)
        smooth_pinch = self._pinch_smoother.update(mid_x, mid_y)

        # Hysteresis pinch detection
        prev_pinching = self._is_pinching
        if not self._is_pinching and pinch_dist < self._pinch_grab_px:
            self._is_pinching = True
        elif self._is_pinching and pinch_dist > self._pinch_release_px:
            self._is_pinching = False

        return HandState(
            detected=True,
            index_xy=smooth_idx,
            pinch_xy=smooth_pinch,
            pinch_dist=pinch_dist,
            is_pinching=self._is_pinching,
            just_pinched=(self._is_pinching and not prev_pinching),
            just_released=(not self._is_pinching and prev_pinching),
            raw_landmarks=raw_pts,
        )

    @staticmethod
    def draw_debug_landmarks(frame_bgr: np.ndarray, tracking: TrackingResult) -> None:
        """Render sleek cyan/gold MediaPipe skeleton landmarks for the `L` hotkey."""
        if tracking.face.detected and tracking.face.raw_landmarks:
            pts = tracking.face.raw_landmarks
            oval = np.array([pts[i] for i in FACE_OVAL_INDICES if i < len(pts)], dtype=np.int32)
            cv2.polylines(frame_bgr, [oval], isClosed=False, color=(255, 225, 100), thickness=1, lineType=cv2.LINE_AA)
            for idx in (33, 263, 10, 61, 291, 13, 14):
                if idx < len(pts):
                    cv2.circle(frame_bgr, pts[idx], 3, (120, 255, 220), -1, cv2.LINE_AA)

        if tracking.hand.detected and tracking.hand.raw_landmarks:
            pts = tracking.hand.raw_landmarks
            for a, b in HAND_CONNECTIONS:
                if a < len(pts) and b < len(pts):
                    cv2.line(frame_bgr, pts[a], pts[b], (255, 230, 100), 2, cv2.LINE_AA)
            for i, p in enumerate(pts):
                col = (100, 255, 180) if i in (4, 8) else (255, 160, 100)
                rad = 6 if i in (4, 8) else 3
                cv2.circle(frame_bgr, p, rad, col, -1, cv2.LINE_AA)

    def close(self) -> None:
        """Release MediaPipe landmarker resources."""
        try:
            self._face_landmarker.close()
        except Exception:
            pass
        try:
            self._hand_landmarker.close()
        except Exception:
            pass
