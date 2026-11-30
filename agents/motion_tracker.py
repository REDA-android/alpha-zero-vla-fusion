from typing import Optional, Tuple
import time
from PIL import Image


class MotionTracker:
    """Lightweight 8x8 block motion detector with velocity tracking & click relocation."""

    def __init__(self, grid_size: int = 8, scene_cut_threshold: float = 45.0):
        self.grid_size = grid_size
        self.scene_cut_threshold = scene_cut_threshold
        self.prev_grid: Optional[bytes] = None
        self.last_hotspot: Tuple[int, int] = (500, 500)
        self.last_motion_score: float = 0.0
        self.last_update_t: float = 0.0
        self.last_scene_cut_t: float = -1.0
        self.velocity: Tuple[float, float] = (0.0, 0.0)  # normalized units/sec in 0..999

    def reset(self) -> None:
        self.prev_grid = None
        self.last_hotspot = (500, 500)
        self.last_motion_score = 0.0
        self.last_update_t = 0.0
        self.last_scene_cut_t = -1.0
        self.velocity = (0.0, 0.0)

    def update(self, frame: Image.Image) -> Tuple[Tuple[int, int], float]:
        """Return ((x_0_999, y_0_999), motion_intensity) and update motion velocity."""
        now = time.time()
        g = self.grid_size
        curr = frame.convert("L").resize((g, g), Image.BILINEAR).tobytes()
        if self.prev_grid is None:
            self.prev_grid = curr
            self.last_update_t = now
            return self.last_hotspot, 0.0

        best_diff = -1
        best_idx = 0
        total_diff = 0
        for idx, (a, b) in enumerate(zip(curr, self.prev_grid)):
            d = abs(a - b)
            total_diff += d
            if d > best_diff:
                best_diff = d
                best_idx = idx

        self.prev_grid = curr
        avg_diff = total_diff / len(curr)
        self.last_motion_score = avg_diff
        dt = max(0.02, now - self.last_update_t) if self.last_update_t > 0 else 0.05
        self.last_update_t = now

        if avg_diff >= self.scene_cut_threshold:
            self.last_scene_cut_t = now
            self.velocity = (0.0, 0.0)

        if best_diff > 4:
            row, col = divmod(best_idx, g)
            new_x = min(max(int((col + 0.5) * 1000 / g), 0), 999)
            new_y = min(max(int((row + 0.5) * 1000 / g), 0), 999)
            if avg_diff < self.scene_cut_threshold:
                raw_vx = (new_x - self.last_hotspot[0]) / dt
                raw_vy = (new_y - self.last_hotspot[1]) / dt
                # Exponential moving average to smooth noisy grid jumps
                self.velocity = (
                    0.35 * raw_vx + 0.65 * self.velocity[0],
                    0.35 * raw_vy + 0.65 * self.velocity[1],
                )
            self.last_hotspot = (new_x, new_y)
        else:
            # Decay velocity when scene is static
            self.velocity = (self.velocity[0] * 0.5, self.velocity[1] * 0.5)

        return self.last_hotspot, avg_diff

    def has_recent_scene_cut(self, since_t: float) -> bool:
        """Return True if a major scene transition happened after since_t."""
        return self.last_scene_cut_t > since_t

    def relocate_point(
        self, x: int, y: int, prompt_t: float, max_shift: int = 160
    ) -> Optional[Tuple[int, int]]:
        """Adjust a delayed Coach coordinate using measured target velocity.

        Returns None if a scene cut occurred after prompt_t (stale target).
        """
        if prompt_t > 0 and self.has_recent_scene_cut(prompt_t):
            return None
        age_s = min(max(0.0, time.time() - prompt_t), 1.5) if prompt_t > 0 else 0.0
        dx = int(max(-max_shift, min(max_shift, self.velocity[0] * age_s * 0.6)))
        dy = int(max(-max_shift, min(max_shift, self.velocity[1] * age_s * 0.6)))
        nx = min(max(int(x) + dx, 0), 999)
        ny = min(max(int(y) + dy, 0), 999)
        return nx, ny

