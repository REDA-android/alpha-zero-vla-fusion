from typing import Optional, Tuple
from PIL import Image


class MotionTracker:
    """Lightweight 8x8 block motion detector using PIL (no heavy dependencies)."""

    def __init__(self, grid_size: int = 8):
        self.grid_size = grid_size
        self.prev_grid: Optional[bytes] = None
        self.last_hotspot: Tuple[int, int] = (500, 500)
        self.last_motion_score: float = 0.0

    def reset(self) -> None:
        self.prev_grid = None
        self.last_hotspot = (500, 500)
        self.last_motion_score = 0.0

    def update(self, frame: Image.Image) -> Tuple[Tuple[int, int], float]:
        """Return ((x_0_999, y_0_999), motion_intensity) of the most active screen region."""
        g = self.grid_size
        curr = frame.convert("L").resize((g, g), Image.BILINEAR).tobytes()
        if self.prev_grid is None:
            self.prev_grid = curr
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

        if best_diff > 4:
            row, col = divmod(best_idx, g)
            x = int((col + 0.5) * 1000 / g)
            y = int((row + 0.5) * 1000 / g)
            self.last_hotspot = (min(max(x, 0), 999), min(max(y, 0), 999))

        return self.last_hotspot, avg_diff
