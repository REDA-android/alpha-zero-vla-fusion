import os
from typing import Tuple
import numpy as np

# Keep 100% of GPU VRAM free for Gemma 4 31B; XLA CPU JIT is <0.2ms for 48x48 frames
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

try:
    import jax
    import jax.numpy as jnp

    _HAS_JAX = True
except Exception:
    jax = None
    jnp = np
    _HAS_JAX = False


def _compute_metrics_impl(prev_arr, curr_arr):
    """Vectorized / XLA-JIT kernel computing frame diff, HUD diff, 8x8 hotspot, and red target."""
    diff_map = jnp.abs(curr_arr - prev_arr)
    gray_diff = jnp.mean(diff_map, axis=2)  # (48, 48)

    mean_diff = jnp.mean(gray_diff)

    # Top 12% (~6 rows) and bottom 12% (~6 rows) HUD bands
    hud_top = jnp.mean(gray_diff[:6, :])
    hud_bot = jnp.mean(gray_diff[-6:, :])
    hud_diff = 0.5 * (hud_top + hud_bot)

    # 8x8 block motion (48x48 -> 8x8 blocks of 6x6)
    blocks = gray_diff.reshape(8, 6, 8, 6).mean(axis=(1, 3))
    flat_idx = jnp.argmax(blocks)
    best_block_diff = jnp.max(blocks)
    row = flat_idx // 8
    col = flat_idx % 8
    hotspot_x = ((col + 0.5) * 1000.0 / 8.0)
    hotspot_y = ((row + 0.5) * 1000.0 / 8.0)

    # Red silhouette detection in upper 80% playfield (rows 0..38)
    play = curr_arr[:38, :, :]
    r = play[:, :, 0]
    g = play[:, :, 1]
    b = play[:, :, 2]
    red_mask = ((r > 155.0) & ((r - g) > 50.0) & ((r - b) > 50.0)).astype(jnp.float32)
    red_count = jnp.sum(red_mask)

    ys = jnp.arange(38, dtype=jnp.float32)[:, None]
    xs = jnp.arange(48, dtype=jnp.float32)[None, :]
    denom = jnp.maximum(red_count, 1.0)
    red_cx = jnp.sum(red_mask * xs) / denom * (999.0 / 47.0)
    red_cy = jnp.sum(red_mask * ys) / denom * (999.0 / 47.0)

    return mean_diff, hud_diff, best_block_diff, hotspot_x, hotspot_y, red_count, red_cx, red_cy


if _HAS_JAX:
    _compute_metrics_jit = jax.jit(_compute_metrics_impl)
else:
    _compute_metrics_jit = _compute_metrics_impl


class FastVisionKernel:
    """Single-pass JAX-JIT (with NumPy fallback) visual telemetry kernel (<0.5 ms)."""

    SIZE = (48, 48)

    def __init__(self) -> None:
        self.prev_arr: np.ndarray | None = None
        self.using_jax: bool = _HAS_JAX

    def reset(self) -> None:
        self.prev_arr = None

    def process(self, frame) -> dict:
        """Compute frame diff, HUD diff, motion hotspot, and red target in one pass."""
        arr = np.asarray(frame.resize(self.SIZE), dtype=np.float32)
        if self.prev_arr is None:
            self.prev_arr = arr
            return {
                "mean_diff": 255.0,
                "hud_diff": 0.0,
                "best_block_diff": 255.0,
                "hotspot": (500, 500),
                "red_count": 0,
                "red_target": (500, 350),
            }

        res = _compute_metrics_jit(self.prev_arr, arr)
        self.prev_arr = arr

        mean_diff, hud_diff, best_block_diff, hx, hy, red_count, rcx, rcy = [
            float(x) for x in res
        ]
        return {
            "mean_diff": mean_diff,
            "hud_diff": hud_diff,
            "best_block_diff": best_block_diff,
            "hotspot": (min(max(int(hx), 0), 999), min(max(int(hy), 0), 999)),
            "red_count": int(red_count),
            "red_target": (min(max(int(rcx), 0), 999), min(max(int(rcy), 0), 999)),
        }
