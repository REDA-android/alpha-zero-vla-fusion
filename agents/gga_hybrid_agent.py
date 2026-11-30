from collections import deque
import io
import json
import time
from typing import Any, Deque, Optional
from PIL import Image

from agents.async_coach import BackgroundCoach
from agents.brief_parser import BriefParser, ParsedBrief
from agents.motion_tracker import MotionTracker
from agents.smart_unstick import SmartUnstick


def to_pixels(params: dict, width: int, height: int) -> dict:
    out = json.loads(json.dumps(params))
    for target in [out, *out.get("steps", [])]:
        if "x" in target and "y" in target:
            target["x"] = min(max(int(target["x"]), 0), 999) * (width - 1) // 999
            target["y"] = min(max(int(target["y"]), 0), 999) * (height - 1) // 999
    return out


class HybridGGAAgent:
    """Dual-System Asynchronous Agent: ~20 FPS Reflex Actor + MotionTracker + Background Gemma 4 31B Coach."""

    def __init__(
        self,
        model: Any,
        processor: Any,
        action_cls: Any,
        reflex_interval_s: float = 0.05,
    ):
        self.model = model
        self.processor = processor
        self.action_cls = action_cls
        self.reflex_interval_s = reflex_interval_s

        self.coach = BackgroundCoach(model=model, processor=processor, max_new_tokens=64)
        self.motion = MotionTracker(grid_size=8)
        self.unstick = SmartUnstick(
            diff_threshold=1.5,
            unstick_turns_threshold=10,
            unstick_seconds_threshold=1.5,
            unstick_cooldown_s=0.6,
            history_len=8,
        )

        self.last_action: str = "none"
        self.last_elapsed: float = float("inf")
        self.thought_s: float = 0.0
        self.turn_count: int = 0
        self.unstick_triggers: int = 0
        self.parsed_brief: Optional[ParsedBrief] = None
        self.last_coach_update_id: int = -1
        self.active_plan_choice: Optional[dict] = None
        self.action_queue: Deque[dict] = deque()

    @property
    def coach_updates(self) -> int:
        return self.coach.coach_updates

    def _reset_game(self, obs: Any) -> None:
        self.last_action = "none"
        self.turn_count = 0
        self.unstick_triggers = 0
        self.last_coach_update_id = -1
        self.active_plan_choice = None
        self.action_queue.clear()
        self.motion.reset()
        self.unstick.reset()
        self.coach.reset()
        self.parsed_brief = BriefParser.parse(
            obs.info.get("description", ""),
            obs.info.get("controls", ""),
        )

    def _build_action(self, choice: dict, width: int, height: int) -> Any:
        tool = choice["tool"]
        params = to_pixels(choice.get("params", {}), width, height)
        return self.action_cls(tool, params)

    def _default_reflex_choice(self) -> dict:
        best = self.unstick.get_best_effective_action()
        if best is not None:
            return best
        keys = self.parsed_brief.suggested_keys if self.parsed_brief else ["Space"]
        k = keys[self.turn_count % min(3, len(keys))]
        return {
            "tool": "sequence",
            "params": {"steps": [{"keys": [k], "buttons": [], "x": 500, "y": 500, "duration_ms": 0}]},
        }

    def step(self, obs: Any, tools: Any = None) -> Any:
        start = time.time()
        if obs.elapsed_s < self.last_elapsed:
            self._reset_game(obs)
        self.last_elapsed = obs.elapsed_s
        self.turn_count += 1

        frame = Image.open(io.BytesIO(obs.image)).convert("RGB")
        frame.thumbnail((768, 768))

        if self.parsed_brief is None:
            self.parsed_brief = BriefParser.parse(
                obs.info.get("description", ""),
                obs.info.get("controls", ""),
            )

        diff = self.unstick.observe(frame, self.last_action, elapsed_s=obs.elapsed_s)
        hotspot, motion_intensity = self.motion.update(frame)
        feedback = self.unstick.get_feedback_summary()
        coach_prompt = (
            f"Brief: {self.parsed_brief.description}\n"
            f"Controls: {self.parsed_brief.controls_raw}\n"
            f"Hints: {self.parsed_brief.hint_text}\n"
            f"Elapsed: {obs.elapsed_s:.1f}s | Screen diff: {diff:.1f} | "
            f"Motion hotspot (0-999): x={hotspot[0]}, y={hotspot[1]} (intensity={motion_intensity:.1f}) | {feedback}\n"
            f"Previous action: {self.last_action}\n"
            "Your action:"
        )
        # Non-blocking submission to BackgroundCoach
        self.coach.submit_observation(frame, coach_prompt)

        # Pull latest Coach plan if updated
        plan_chunk, update_id = self.coach.get_latest_plan()
        if plan_chunk and update_id != self.last_coach_update_id:
            self.last_coach_update_id = update_id
            self.action_queue.clear()
            self.action_queue.extend(plan_chunk)
            self.active_plan_choice = plan_chunk[-1]

        # 1. Proactive Start-Screen Unlocker during first 4 turns while Coach warms up
        if self.turn_count <= 4 and self.active_plan_choice is None:
            choice = self.unstick.next_start_unlock_choice()
        # 2. Temporal / Turn Stuck Detector with cooldown
        elif self.unstick.is_stuck(elapsed_s=obs.elapsed_s):
            self.unstick_triggers += 1
            self.unstick.mark_unstick_fired(obs.elapsed_s)
            self.action_queue.clear()
            choice = self.unstick.next_recovery_choice(self.parsed_brief.suggested_keys)
        # 3. Execute queued Action Chunk from BackgroundCoach
        elif self.action_queue:
            choice = self.action_queue.popleft()
        # 4. Maintain active Coach plan with real-time motion hotspot aim-assist for mouse games
        elif self.active_plan_choice is not None:
            choice = json.loads(json.dumps(self.active_plan_choice))
            if (
                self.parsed_brief.uses_mouse
                and motion_intensity > 3.0
                and choice.get("tool") == "sequence"
                and choice.get("params", {}).get("steps")
            ):
                choice["params"]["steps"][0]["x"] = hotspot[0]
                choice["params"]["steps"][0]["y"] = hotspot[1]
        else:
            choice = self._default_reflex_choice()

        self.last_action = json.dumps(choice)
        self.thought_s = time.time() - start

        if self.reflex_interval_s > self.thought_s:
            time.sleep(self.reflex_interval_s - self.thought_s)

        return self._build_action(choice, obs.info["width"], obs.info["height"])
