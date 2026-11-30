from collections import deque
from typing import Deque, Dict, Optional, Tuple
from PIL import Image


class SmartUnstick:
    """Detects frozen/menu screens via grayscale frame diffs + elapsed time and tracks action outcomes."""

    def __init__(
        self,
        diff_threshold: float = 1.5,
        unstick_turns_threshold: int = 10,
        unstick_seconds_threshold: float = 1.5,
        unstick_cooldown_s: float = 0.6,
        history_len: int = 8,
    ):
        self.diff_threshold = diff_threshold
        self.unstick_turns_threshold = unstick_turns_threshold
        self.unstick_seconds_threshold = unstick_seconds_threshold
        self.unstick_cooldown_s = unstick_cooldown_s
        self.prev_thumb: Optional[bytes] = None
        self.stagnant_turns: int = 0
        self.last_change_s: float = 0.0
        self.stagnant_duration_s: float = 0.0
        self.last_unstick_s: float = -10.0
        self.recovery_idx: int = 0
        self.recent_outcomes: Deque[Tuple[str, float]] = deque(maxlen=history_len)
        self.action_stats: Dict[str, Tuple[int, float]] = {}
        self.frame_hashes: Deque[bytes] = deque(maxlen=10)
        self.loop_detected: bool = False
        self.loop_triggers: int = 0

    def reset(self) -> None:
        self.prev_thumb = None
        self.stagnant_turns = 0
        self.last_change_s = 0.0
        self.stagnant_duration_s = 0.0
        self.last_unstick_s = -10.0
        self.recovery_idx = 0
        self.recent_outcomes.clear()
        self.action_stats.clear()
        self.frame_hashes.clear()
        self.loop_detected = False
        self.loop_triggers = 0

    @staticmethod
    def _downsample(frame: Image.Image) -> bytes:
        return frame.convert("L").resize((64, 64), Image.BILINEAR).tobytes()

    @staticmethod
    def _hash16(frame: Image.Image) -> bytes:
        # Quantized 16x16 perceptual signature robust to minor UI cursor/sparkle jitter
        raw = frame.convert("L").resize((16, 16), Image.BILINEAR).tobytes()
        return bytes((b >> 4) for b in raw)

    def observe(self, frame: Image.Image, last_action: str, elapsed_s: float = 0.0) -> float:
        """Compute frame difference [0..255], perceptual loop detection, and stagnation."""
        curr = self._downsample(frame)
        h16 = self._hash16(frame)
        self.frame_hashes.append(h16)

        # Detect 2-frame / 3-frame oscillation loops (same quantized screen >= 4 times in last 10 frames)
        if len(self.frame_hashes) >= 6 and self.frame_hashes.count(h16) >= 4:
            if not self.loop_detected:
                self.loop_triggers += 1
            self.loop_detected = True
        else:
            self.loop_detected = False

        if self.prev_thumb is None:
            self.prev_thumb = curr
            self.last_change_s = elapsed_s
            self.stagnant_duration_s = 0.0
            return 255.0

        diff = sum(abs(a - b) for a, b in zip(curr, self.prev_thumb)) / len(curr)
        self.prev_thumb = curr

        if diff < self.diff_threshold:
            self.stagnant_turns += 1
            self.stagnant_duration_s = max(0.0, elapsed_s - self.last_change_s)
        else:
            self.stagnant_turns = 0
            self.last_change_s = elapsed_s
            self.stagnant_duration_s = 0.0

        if last_action and last_action != "none":
            self.recent_outcomes.append((last_action, diff))
            cnt, total = self.action_stats.get(last_action, (0, 0.0))
            self.action_stats[last_action] = (cnt + 1, total + diff)

        return diff

    def is_stuck(self, elapsed_s: float = 0.0, is_turn_based: bool = False) -> bool:
        if (elapsed_s - self.last_unstick_s) < self.unstick_cooldown_s:
            return False
        turns_thresh = self.unstick_turns_threshold * 2 if is_turn_based else self.unstick_turns_threshold
        secs_thresh = self.unstick_seconds_threshold * 2.0 if is_turn_based else self.unstick_seconds_threshold
        return (
            self.stagnant_duration_s >= secs_thresh
            or self.stagnant_turns >= turns_thresh
            or (self.loop_detected and not is_turn_based)
        )

    def mark_unstick_fired(self, elapsed_s: float) -> None:
        self.last_unstick_s = elapsed_s

    def get_feedback_summary(self) -> str:
        """Return compact feedback for the VLM Coach prompt about recent action effectiveness."""
        if not self.recent_outcomes:
            return "No prior actions yet."
        parts = []
        for act, diff in list(self.recent_outcomes)[-3:]:
            status = "changed screen" if diff >= self.diff_threshold else "NO screen change"
            parts.append(f"{act[:50]} -> {status} (diff={diff:.1f})")
        stuck_note = ""
        if self.is_stuck():
            stuck_note = (
                f" WARNING: Screen stagnant for {self.stagnant_duration_s:.1f}s ({self.stagnant_turns} turns)! "
                "Do NOT repeat the previous action; click a Start/Play button or try a different key."
            )
        return "Recent: " + " ; ".join(parts) + stuck_note

    def next_start_unlock_choice(self) -> dict:
        """Proactive Start-Screen Unlocker sequence for the first seconds of a game."""
        start_moves = [
            {"tool": "click", "params": {"x": 500, "y": 500}},
            {"tool": "press_key", "params": {"key": "Space"}},
            {"tool": "click", "params": {"x": 500, "y": 650}},
            {"tool": "press_key", "params": {"key": "Enter"}},
            {"tool": "click", "params": {"x": 500, "y": 420}},
        ]
        choice = start_moves[self.recovery_idx % len(start_moves)]
        self.recovery_idx += 1
        return choice

    def next_recovery_choice(self, suggested_keys=None) -> dict:
        """Return a diverse recovery action dict (0-999 normalized coordinates)."""
        keys = suggested_keys or ["Space", "Enter", "ArrowRight", "ArrowLeft", "ArrowUp", "w", "d"]
        k0 = keys[0]
        k1 = keys[min(1, len(keys) - 1)]
        k2 = keys[min(2, len(keys) - 1)]
        candidates = [
            {"tool": "click", "params": {"x": 500, "y": 500}},
            {"tool": "press_key", "params": {"key": "Space"}},
            {"tool": "click", "params": {"x": 500, "y": 650}},
            {"tool": "press_key", "params": {"key": "Enter"}},
            {"tool": "sequence", "params": {"steps": [{"keys": [k0], "buttons": [], "x": 500, "y": 500, "duration_ms": 0}]}},
            {"tool": "sequence", "params": {"steps": [{"keys": [k1], "buttons": [], "x": 500, "y": 500, "duration_ms": 0}]}},
            {"tool": "sequence", "params": {"steps": [{"keys": [k2, "Space"], "buttons": [], "x": 500, "y": 500, "duration_ms": 0}]}},
            {"tool": "click", "params": {"x": 350, "y": 500}},
            {"tool": "click", "params": {"x": 650, "y": 500}},
        ]
        choice = candidates[self.recovery_idx % len(candidates)]
        self.recovery_idx += 1
        return choice

    def get_best_effective_action(self) -> Optional[dict]:
        """Return the previously tried action with highest average screen-change score."""
        import json
        best_score = 2.0
        best_act = None
        for act_str, (cnt, total_diff) in self.action_stats.items():
            avg = total_diff / max(1, cnt)
            if avg > best_score:
                try:
                    parsed = json.loads(act_str)
                    if isinstance(parsed, dict) and "tool" in parsed:
                        best_score = avg
                        best_act = parsed
                except Exception:
                    continue
        return best_act
