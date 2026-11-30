import json
import math
from typing import Dict, List, Optional, Tuple


class AlphaEvolveUCT:
    """AlphaGo UCT bandit + Genie transition memory + OpenEvolve MAP-Elites + UI-Shift affordance (<0.1 ms)."""

    def __init__(self, exploration_c: float = 1.4) -> None:
        self.exploration_c = exploration_c
        self.total_steps: int = 0
        # action_json -> [count, total_reward, sum_dx, sum_dy, total_hud]
        self.stats: Dict[str, List[float]] = {}
        # MAP-Elites niche -> (best_action_json, best_avg_reward)
        self.niches: Dict[str, Tuple[str, float]] = {}
        self.evolved_macros: List[str] = []
        self.evolutions_count: int = 0

    def reset(self) -> None:
        self.total_steps = 0
        self.stats.clear()
        self.niches.clear()
        self.evolved_macros.clear()
        self.evolutions_count = 0

    @staticmethod
    def _classify_niche(action_json: str) -> str:
        try:
            obj = json.loads(action_json)
            tool = obj.get("tool", "")
            if tool in ("click", "move"):
                return "mouse_action"
            if tool == "sequence":
                steps = obj.get("params", {}).get("steps", [])
                if steps and isinstance(steps[0], dict) and len(steps[0].get("keys", [])) >= 2:
                    return "combo_macro"
            return "single_key"
        except Exception:
            return "single_key"

    def record(
        self,
        action_json: str,
        mean_diff: float,
        hud_diff: float,
        dx: int = 0,
        dy: int = 0,
    ) -> None:
        if not action_json or action_json == "none":
            return
        self.total_steps += 1
        # UI-Shift affordance: reward controllable state transitions + real HUD progress
        affordance = min(mean_diff, 25.0) * (0.35 if 1.5 <= mean_diff <= 25.0 else 0.15)
        reward = min(hud_diff, 30.0) * 2.5 + affordance
        entry = self.stats.get(action_json)
        if entry is None:
            self.stats[action_json] = [1.0, reward, float(dx), float(dy), float(hud_diff)]
        else:
            entry[0] += 1.0
            entry[1] += reward
            entry[2] += float(dx)
            entry[3] += float(dy)
            entry[4] += float(hud_diff)

        cur_entry = self.stats[action_json]
        avg_r = cur_entry[1] / max(1.0, cur_entry[0])
        niche = self._classify_niche(action_json)
        best_niche = self.niches.get(niche)
        if best_niche is None or avg_r > best_niche[1]:
            self.niches[niche] = (action_json, avg_r)

    @staticmethod
    def _extract_keys(action_json: str) -> List[str]:
        try:
            obj = json.loads(action_json)
            tool = obj.get("tool")
            params = obj.get("params", {})
            if tool == "press_key" and "key" in params:
                return [str(params["key"])]
            if tool == "sequence":
                steps = params.get("steps", [])
                if steps and isinstance(steps[0], dict):
                    return [str(k) for k in steps[0].get("keys", [])]
        except Exception:
            pass
        return []

    def evolve_macro(self) -> Optional[dict]:
        """AlphaEvolve: cross the top-2 distinct key actions into a simultaneous sequence macro."""
        if len(self.stats) < 2:
            return None

        ranked = sorted(
            self.stats.items(),
            key=lambda kv: kv[1][1] / max(1.0, kv[1][0]),
            reverse=True,
        )

        k1_list: List[str] = []
        k2_list: List[str] = []
        for act_str, _ in ranked[:6]:
            keys = self._extract_keys(act_str)
            if not keys:
                continue
            if not k1_list:
                k1_list = keys
            elif keys[0] not in k1_list:
                k2_list = keys
                break

        if not k1_list or not k2_list:
            return None

        merged = list(dict.fromkeys([*k1_list, *k2_list]))[:3]
        macro = {
            "tool": "sequence",
            "params": {"steps": [{"keys": merged, "buttons": [], "x": 500, "y": 500, "duration_ms": 0}]},
        }
        macro_json = json.dumps(macro)
        if macro_json not in self.stats and macro_json not in self.evolved_macros:
            self.evolved_macros.append(macro_json)
            self.evolutions_count += 1
        return macro

    def select_action(self, suggested_keys: List[str]) -> dict:
        """AlphaGo UCT selection over suggested keys + evolved simultaneous macros."""
        candidates: List[dict] = []
        for k in (suggested_keys or ["Space"])[:5]:
            candidates.append(
                {
                    "tool": "sequence",
                    "params": {"steps": [{"keys": [k], "buttons": [], "x": 500, "y": 500, "duration_ms": 0}]},
                }
            )
        for m_str in self.evolved_macros[-3:]:
            try:
                candidates.append(json.loads(m_str))
            except Exception:
                continue
        for elite_json, _ in self.niches.values():
            try:
                elite_obj = json.loads(elite_json)
                if elite_obj not in candidates:
                    candidates.append(elite_obj)
            except Exception:
                continue

        ln_n = math.log(max(2, self.total_steps + 1))
        best_score = -1e9
        best_act = candidates[0]

        for act in candidates:
            act_str = json.dumps(act)
            entry = self.stats.get(act_str)
            if entry is None:
                # Optimistic bonus for untried evolved macro / key
                return act
            n_a, total_r = entry[0], entry[1]
            mean_r = total_r / n_a
            uct = mean_r + self.exploration_c * math.sqrt(ln_n / n_a)
            if uct > best_score:
                best_score = uct
                best_act = act

        return best_act

    def get_genie_summary(self) -> str:
        """Compact Genie transition + Aeneas attribution note for the VLM Coach."""
        if not self.stats:
            return "Genie memory: warming up."
        best_str, entry = max(
            self.stats.items(),
            key=lambda kv: kv[1][1] / max(1.0, kv[1][0]),
        )
        n_a = max(1.0, entry[0])
        avg_r = entry[1] / n_a
        avg_dx = entry[2] / n_a
        avg_dy = entry[3] / n_a
        keys = self._extract_keys(best_str)
        label = "+".join(keys) if keys else best_str[:30]
        return (
            f"Genie best=[{label}] R={avg_r:.1f} "
            f"(dxy=({avg_dx:+.0f},{avg_dy:+.0f}), evolved={self.evolutions_count})"
        )
