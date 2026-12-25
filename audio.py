"""Non-blocking Pygame mixer wrapper with graceful headless fallback."""

from __future__ import annotations

from pathlib import Path


class SoundManager:
    """Plays synthesized WAV sound effects without ever blocking or crashing."""

    def __init__(self, sfx_paths: dict[str, Path]) -> None:
        self.enabled = False
        self._sounds: dict[str, object] = {}
        try:
            import pygame

            pygame.mixer.init(frequency=22050, size=-16, channels=1, buffer=512)
            for name, path in sfx_paths.items():
                key = Path(path).stem
                if Path(path).exists():
                    self._sounds[key] = pygame.mixer.Sound(str(path))
            self.enabled = True
        except Exception as exc:  # pragma: no cover - hardware dependent
            print(f"[audio] Running muted (audio device unavailable: {exc})")
            self.enabled = False

    def play(self, name: str, volume: float = 0.75) -> None:
        """Fire-and-forget sound playback."""
        if not self.enabled:
            return
        snd = self._sounds.get(name)
        if snd is None:
            return
        try:
            snd.set_volume(max(0.0, min(1.0, volume)))
            snd.play()
        except Exception:
            pass

    def close(self) -> None:
        """Cleanly shut down mixer if active."""
        if not self.enabled:
            return
        try:
            import pygame

            pygame.mixer.quit()
        except Exception:
            pass
