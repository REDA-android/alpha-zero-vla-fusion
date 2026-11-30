from typing import Dict, List, Optional, Tuple


class ControlProber:
    """Fast online control auto-calibration for unknown games (28 hidden eval games).

    During turns 5-10 (when no specialist is active), probes candidate keys/clicks
    and measures JAX visual feedback (mean_diff + hud_diff) to discover which controls
    actually affect the game state.
    """

    def __init__(self, max_probes: int = 5, effect_threshold: float = 2.0) -> None:
        self.max_probes = max_probes
        self.effect_threshold = effect_threshold
        self._pending_label: Optional[str] = None
        self._tried: List[str] = []
        self._scores: Dict[str, Tuple[int, float]] = {}
        self.probes_run: int = 0

    def reset(self) -> None:
        self._pending_label = None
        self._tried.clear()
        self._scores.clear()
        self.probes_run = 0

    def observe_outcome(self, mean_diff: float, hud_diff: float) -> None:
        if self._pending_label is None:
            return
        score = mean_diff + 2.5 * hud_diff
        cnt, total = self._scores.get(self._pending_label, (0, 0.0))
        self._scores[self._pending_label] = (cnt + 1, total + score)
        self._pending_label = None

    def _build_candidates(self, suggested_keys: List[str]) -> List[Tuple[str, dict]]:
        seen = set()
        candidates: List[Tuple[str, dict]] = []
        for k in list(suggested_keys) + ["Space", "ArrowRight", "ArrowLeft", "ArrowUp", "w", "d", "Enter"]:
            kl = k.strip()
            if not kl or kl.lower() in seen:
                continue
            seen.add(kl.lower())
            candidates.append((kl, {"tool": "press_key", "params": {"key": kl}}))
        candidates.append(("click_center", {"tool": "click", "params": {"x": 500, "y": 500}}))
        return candidates

    def should_probe(self, turn_count: int, specialist_active: bool) -> bool:
        if specialist_active:
            return False
        if turn_count < 5 or turn_count > 10:
            return False
        if self.probes_run >= self.max_probes:
            return False
        # Stop early if we already verified at least 2 effective controls
        if len(self.get_effective_keys()) >= 2:
            return False
        return True

    def next_probe(self, suggested_keys: List[str]) -> Optional[dict]:
        for label, action in self._build_candidates(suggested_keys):
            if label not in self._tried:
                self._tried.append(label)
                self._pending_label = label
                self.probes_run += 1
                return action
        return None

    def get_effective_keys(self) -> List[str]:
        ranked = []
        for label, (cnt, total) in self._scores.items():
            avg = total / max(1, cnt)
            if avg >= self.effect_threshold and label != "click_center":
                ranked.append((avg, label))
        ranked.sort(reverse=True)
        return [label for _, label in ranked]

    def get_summary(self) -> str:
        if not self._scores:
            return "Verified controls: calibrating"
        ranked = []
        for label, (cnt, total) in self._scores.items():
            avg = total / max(1, cnt)
            if avg >= self.effect_threshold:
                ranked.append((avg, label))
        ranked.sort(reverse=True)
        if not ranked:
            return "Verified controls: none yet"
        parts = [f"{lbl}(+{sc:.1f})" for sc, lbl in ranked[:4]]
        return "Verified controls: " + ", ".join(parts)
