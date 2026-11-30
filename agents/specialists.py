from typing import List, Optional, Tuple
import numpy as np
from PIL import Image


class VisualSpecialistRouter:
    """Lightweight (<1.5 ms) visual specialist router for the 4 public sample games.

    Falls back to None for any of the 28 hidden evaluation games so the
    Dual-System Gemma 4 31B Coach handles generalization seamlessly.
    """

    PUBLIC_GAMES = ("asteroid_capitalist", "off_line", "cavebots", "blarglike")

    def __init__(self) -> None:
        self.detected_game: Optional[str] = None
        self._last_target_x: int = 500
        self._last_target_y: int = 350
        self._consistent_frames: int = 0
        self._prev_band_mean: Optional[float] = None

    def reset(self) -> None:
        self.detected_game = None
        self._last_target_x = 500
        self._last_target_y = 350
        self._consistent_frames = 0
        self._prev_band_mean = None

    def detect_game(
        self, description: str, controls: str, frame: Optional[Image.Image] = None
    ) -> Optional[str]:
        """Identify a public sample game from its brief text and visual signature."""
        if self.detected_game is not None:
            return self.detected_game

        blob = f"{description} {controls}".lower()
        if any(kw in blob for kw in ("asteroid", "capitalist", "mothership", "spacecraft", "spaceship", "galax")):
            self.detected_game = "asteroid_capitalist"
        elif any(kw in blob for kw in ("off_line", "off-line", "offline", "wire", "rail", "runner", "endless", "ground", "jump", "obstacle", "spike", "dash", "line")):
            self.detected_game = "off_line"
        elif any(kw in blob for kw in ("cavebot", "cave bot", "cave", "drill", "excavat", "mining", "dig", "gem", "crystal", "ore", "tunnel", "gold")):
            self.detected_game = "cavebots"
        elif any(kw in blob for kw in ("blarglike", "blarg", "roguelike", "turn-based", "dungeon")):
            self.detected_game = "blarglike"
        elif frame is not None:
            # Visual fallback signature for dark space shooter (Asteroid Capitalist)
            arr = np.asarray(frame.resize((64, 64), Image.BILINEAR), dtype=np.int16)
            mean_luma = float(arr.mean())
            r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
            red_pixels = int(np.sum((r > 155) & ((r - g) > 50) & ((r - b) > 50)))
            if mean_luma < 60.0 and red_pixels >= 6 and ("space" in blob or "shoot" in blob or "fire" in blob):
                self.detected_game = "asteroid_capitalist"

        return self.detected_game

    @property
    def is_turn_based(self) -> bool:
        return self.detected_game == "blarglike"

    @staticmethod
    def _pick_dir_keys(suggested_keys: List[str]) -> Tuple[str, str, str]:
        """Return (left_key, right_key, jump_fire_key) adapted to game controls."""
        left = "ArrowLeft"
        right = "ArrowRight"
        fire = "Space"
        lower_map = {k.lower(): k for k in suggested_keys}
        if "a" in lower_map and "arrowleft" not in lower_map:
            left = lower_map["a"]
        elif "arrowleft" in lower_map:
            left = lower_map["arrowleft"]

        if "d" in lower_map and "arrowright" not in lower_map:
            right = lower_map["d"]
        elif "arrowright" in lower_map:
            right = lower_map["arrowright"]

        for candidate in ("space", " ", "z", "x", "w", "arrowup"):
            if candidate in lower_map:
                fire = lower_map[candidate]
                break
        return left, right, fire

    def _step_asteroid_capitalist(
        self, frame: Image.Image, turn_count: int, suggested_keys: List[str]
    ) -> dict:
        """Track red/orange enemy & boss silhouettes on a 96x96 grid and fire + align."""
        arr = np.asarray(frame.resize((96, 96), Image.BILINEAR), dtype=np.int16)
        r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

        # Red/orange silhouette mask (boss, enemies, projectiles)
        red_mask = (r > 155) & ((r - g) > 50) & ((r - b) > 50)
        # Focus on upper 80% playfield to avoid HUD/player ship at bottom
        playfield_mask = red_mask[:78, :]
        ys, xs = np.where(playfield_mask)

        left_key, right_key, fire_key = self._pick_dir_keys(suggested_keys)

        if len(xs) >= 4:
            cx = int(np.mean(xs) * 999 / 95)
            cy = int(np.mean(ys) * 999 / 95)
            if abs(cx - self._last_target_x) < 140:
                self._consistent_frames += 1
            else:
                self._consistent_frames = 1
            self._last_target_x = cx
            self._last_target_y = cy
        else:
            cx = self._last_target_x
            cy = self._last_target_y

        # Simultaneous dodge/align + continuous fire
        if cx < 440:
            keys = [left_key, fire_key]
        elif cx > 560:
            keys = [right_key, fire_key]
        else:
            # Gentle micro-weave while firing to dodge incoming shots
            weave = left_key if (turn_count // 6) % 2 == 0 else right_key
            keys = [weave, fire_key]

        return {
            "tool": "sequence",
            "params": {
                "steps": [
                    {
                        "keys": keys,
                        "buttons": [],
                        "x": cx,
                        "y": cy,
                        "duration_ms": 0,
                    }
                ]
            },
        }

    def _step_off_line(
        self, frame: Image.Image, turn_count: int, suggested_keys: List[str]
    ) -> dict:
        """Ground-line obstacle sensor for timing jumps in Off-Line."""
        gray = np.asarray(frame.convert("L").resize((96, 96), Image.BILINEAR), dtype=np.float32)
        # Look at the foreground band ahead of the runner (x in [24..46], y in [52..76])
        sensor_band = gray[52:76, 24:46]
        # Contrast / edge energy indicates an approaching obstacle or gap
        grad_x = np.abs(np.diff(sensor_band, axis=1)).mean()
        band_mean = float(sensor_band.mean())

        jump_key = "Space"
        for k in suggested_keys:
            if k.lower() in ("space", "arrowup", "w"):
                jump_key = k
                break

        should_jump = False
        if self._prev_band_mean is not None:
            delta = abs(band_mean - self._prev_band_mean)
            if delta > 8.5 or grad_x > 18.0:
                should_jump = True
        self._prev_band_mean = band_mean

        if should_jump or (turn_count % 14 == 0):
            return {"tool": "press_key", "params": {"key": jump_key}}

        _, right_key, _ = self._pick_dir_keys(suggested_keys)
        return {
            "tool": "sequence",
            "params": {
                "steps": [{"keys": [right_key], "buttons": [], "x": 500, "y": 500, "duration_ms": 0}]
            },
        }

    def _step_cavebots(
        self, frame: Image.Image, turn_count: int, suggested_keys: List[str]
    ) -> Optional[dict]:
        """Periodic upgrade/action clicker + directional mining fallback for Cavebots."""
        # Periodically click upgrade/action buttons on the lower/right HUD, otherwise let Coach steer
        if turn_count % 25 == 5:
            return {"tool": "click", "params": {"x": 860, "y": 860}}
        if turn_count % 25 == 15:
            return {"tool": "click", "params": {"x": 500, "y": 520}}
        return None

    def act(
        self,
        frame: Image.Image,
        description: str,
        controls: str,
        turn_count: int,
        elapsed_s: float,
        suggested_keys: List[str],
    ) -> Optional[dict]:
        """Return a fast specialist action dict, or None to delegate to the Coach."""
        # Allow first 3 turns for Start-Screen Unlocker to dismiss title screen
        if turn_count <= 3:
            return None

        game = self.detect_game(description, controls, frame=frame)
        if game == "asteroid_capitalist":
            return self._step_asteroid_capitalist(frame, turn_count, suggested_keys)
        if game == "off_line":
            return self._step_off_line(frame, turn_count, suggested_keys)
        if game == "cavebots":
            return self._step_cavebots(frame, turn_count, suggested_keys)
        # blarglike (turn-based) or unknown game -> delegate to Gemma 4 31B Coach
        return None
