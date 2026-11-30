from collections import deque
import io
import json
import time
from typing import Any, Deque, Optional
from PIL import Image

from agents.async_coach import BackgroundCoach
from agents.brief_parser import BriefParser, ParsedBrief
from agents.control_prober import ControlProber
from agents.evolution_uct import AlphaEvolveUCT
from agents.jax_vision import FastVisionKernel
from agents.motion_tracker import MotionTracker
from agents.smart_unstick import SmartUnstick
from agents.specialists import VisualSpecialistRouter
from agents.timing_gate import AdaptiveTimingGate
from agents.visual_grid import VisualGridOverlay


def to_pixels(params: dict, width: int, height: int) -> dict:
    out = json.loads(json.dumps(params))
    for target in [out, *out.get("steps", [])]:
        if "x" in target and "y" in target:
            target["x"] = min(max(int(target["x"]), 0), 999) * (width - 1) // 999
            target["y"] = min(max(int(target["y"]), 0), 999) * (height - 1) // 999
    return out


class HybridGGAAgent:
    """Dual-System Asynchronous Agent (v16): Set-of-Mark Grid + Cradle Reflection + MAP-Elites + ControlProber + Astra + JAX + Gemma 4 31B."""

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

        self.coach = BackgroundCoach(model=model, processor=processor, max_new_tokens=80)
        self.motion = MotionTracker(grid_size=8)
        self.vision = FastVisionKernel()
        self.timing_gate = AdaptiveTimingGate(switch_threshold=0.25, max_hold_s=1.2)
        self.uct = AlphaEvolveUCT(exploration_c=1.4)
        self.specialist = VisualSpecialistRouter()
        self.prober = ControlProber(max_probes=5, effect_threshold=2.0)
        self.grid = VisualGridOverlay(divisions=4)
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
        self.specialist_hits: int = 0
        self.relocated_clicks: int = 0
        self.hud_events: int = 0
        self.prev_hotspot: tuple[int, int] = (500, 500)
        self.parsed_brief: Optional[ParsedBrief] = None
        self.last_coach_update_id: int = -1
        self.active_plan_choice: Optional[dict] = None
        self.action_queue: Deque[dict] = deque()
        self.astra_buffer: Deque[tuple[float, Image.Image]] = deque(maxlen=6)

    @property
    def coach_updates(self) -> int:
        return self.coach.coach_updates

    def _reset_game(self, obs: Any) -> None:
        self.last_action = "none"
        self.turn_count = 0
        self.unstick_triggers = 0
        self.specialist_hits = 0
        self.relocated_clicks = 0
        self.hud_events = 0
        self.prev_hotspot = (500, 500)
        self.last_coach_update_id = -1
        self.active_plan_choice = None
        self.action_queue.clear()
        self.astra_buffer.clear()
        self.motion.reset()
        self.vision.reset()
        self.timing_gate.reset()
        self.uct.reset()
        self.specialist.reset()
        self.prober.reset()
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

    def _relocate_choice(self, choice: dict, prompt_t: float) -> Optional[dict]:
        """Relocate delayed click/move/aim coordinates using MotionTracker velocity."""
        out = json.loads(json.dumps(choice))
        tool = out.get("tool")
        params = out.get("params", {})

        if tool in ("click", "move") and "x" in params and "y" in params:
            reloc = self.motion.relocate_point(params["x"], params["y"], prompt_t)
            if reloc is None:
                return None
            if reloc != (params["x"], params["y"]):
                self.relocated_clicks += 1
            params["x"], params["y"] = reloc
        elif tool == "sequence":
            steps = params.get("steps", [])
            if steps and isinstance(steps[0], dict) and "x" in steps[0] and "y" in steps[0]:
                if steps[0].get("buttons"):
                    reloc = self.motion.relocate_point(steps[0]["x"], steps[0]["y"], prompt_t)
                    if reloc is None:
                        return None
                    if reloc != (steps[0]["x"], steps[0]["y"]):
                        self.relocated_clicks += 1
                    steps[0]["x"], steps[0]["y"] = reloc
        return out

    def _default_reflex_choice(self) -> dict:
        keys = self.prober.get_effective_keys() or (
            self.parsed_brief.suggested_keys if self.parsed_brief else ["Space"]
        )
        return self.uct.select_action(keys)

    def _get_astra_prev_frame(self, now_s: float) -> Optional[Image.Image]:
        """Return a frame from ~0.35s-0.8s ago for Project Astra temporal context."""
        for ts, img in self.astra_buffer:
            if 0.30 <= (now_s - ts) <= 1.0:
                return img
        if len(self.astra_buffer) >= 3:
            return self.astra_buffer[0][1]
        return None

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
        vmetrics = self.vision.process(frame)
        hud_diff = vmetrics["hud_diff"]
        if hud_diff > 3.0:
            self.hud_events += 1
        self.prober.observe_outcome(vmetrics["mean_diff"], hud_diff)

        # Record action outcome in AlphaGo UCT + Genie transition memory
        dx = hotspot[0] - self.prev_hotspot[0]
        dy = hotspot[1] - self.prev_hotspot[1]
        self.prev_hotspot = hotspot
        self.uct.record(self.last_action, mean_diff=vmetrics["mean_diff"], hud_diff=hud_diff, dx=dx, dy=dy)
        if self.turn_count % 20 == 0:
            self.uct.evolve_macro()

        # 0. Fast Visual Specialist Router for recognized public games
        specialist_choice = self.specialist.act(
            frame=frame,
            description=self.parsed_brief.description,
            controls=self.parsed_brief.controls_raw,
            turn_count=self.turn_count,
            elapsed_s=obs.elapsed_s,
            suggested_keys=self.parsed_brief.suggested_keys,
        )

        # Quantum-inspired AdaptiveTimingGate + Project Astra 2-frame memory + Genie/Aeneas + ControlProber
        if self.timing_gate.should_query(
            now_s=obs.elapsed_s,
            mean_diff=vmetrics["mean_diff"],
            hud_diff=hud_diff,
            has_active_plan=self.active_plan_choice is not None,
            specialist_active=specialist_choice is not None,
        ):
            feedback = self.unstick.get_feedback_summary()
            genie_note = self.uct.get_genie_summary()
            probe_note = self.prober.get_summary()
            if hud_diff > 2.0 or (diff >= 2.5 and not self.unstick.loop_detected):
                reflection = f"Self-Reflection: SUCCESS (HUD delta={hud_diff:.1f}, scene diff={diff:.1f})."
            else:
                reflection = (
                    f"Self-Reflection: FAILED/STAGNANT (diff={diff:.1f}, loop={self.unstick.loop_detected}). "
                    "Do NOT repeat the previous action; try a different grid coordinate or key."
                )
            coach_prompt = (
                f"Brief: {self.parsed_brief.description}\n"
                f"Controls: {self.parsed_brief.controls_raw}\n"
                f"Hints: {self.parsed_brief.hint_text}\n"
                f"{self.parsed_brief.genre_directive}\n"
                f"{probe_note}\n"
                f"{reflection}\n"
                f"Elapsed: {obs.elapsed_s:.1f}s | Motion hotspot (0-999): x={hotspot[0]}, y={hotspot[1]} (intensity={motion_intensity:.1f}) | "
                f"{genie_note} | {feedback}\n"
                f"Previous action: {self.last_action}\n"
                "Your action:"
            )
            prev_frame = self._get_astra_prev_frame(obs.elapsed_s)
            coach_frame = self.grid.annotate(frame)
            self.coach.submit_observation(coach_frame, coach_prompt, prev_frame=prev_frame)

        # Store compressed thumbnail in Astra temporal buffer every 2 turns
        if self.turn_count % 2 == 1:
            thumb = frame.copy()
            thumb.thumbnail((384, 384))
            self.astra_buffer.append((obs.elapsed_s, thumb))

        # Pull latest Coach plan if updated, applying dynamic click relocation
        plan_chunk, update_id, prompt_t = self.coach.get_latest_plan()
        if plan_chunk and update_id != self.last_coach_update_id:
            self.last_coach_update_id = update_id
            relocated_chunk = []
            for item in plan_chunk:
                reloc_item = self._relocate_choice(item, prompt_t)
                if reloc_item is not None:
                    relocated_chunk.append(reloc_item)
            if relocated_chunk:
                self.action_queue.clear()
                self.action_queue.extend(relocated_chunk)
                self.active_plan_choice = relocated_chunk[-1]

        is_tb = self.specialist.is_turn_based
        is_stuck_now = self.unstick.is_stuck(elapsed_s=obs.elapsed_s, is_turn_based=is_tb)

        # 1. Proactive Start-Screen Unlocker during first 4 turns while Coach warms up
        if self.turn_count <= 4 and self.active_plan_choice is None and specialist_choice is None:
            choice = self.unstick.next_start_unlock_choice()
        # 2. Online Control Auto-Calibration (turns 5-10) for unknown/hidden games
        elif (
            self.active_plan_choice is None
            and self.prober.should_probe(self.turn_count, specialist_active=(specialist_choice is not None))
        ):
            probe_choice = self.prober.next_probe(self.parsed_brief.suggested_keys)
            choice = probe_choice if probe_choice is not None else self._default_reflex_choice()
        # 3. Visual Specialist for recognized public games (unless stuck)
        elif specialist_choice is not None and not is_stuck_now:
            self.specialist_hits += 1
            choice = specialist_choice
        # 4. Temporal / Loop Stuck Detector with cooldown (relaxed for turn-based games)
        elif is_stuck_now and not (is_tb and self.turn_count % 3 != 0):
            self.unstick_triggers += 1
            self.unstick.mark_unstick_fired(obs.elapsed_s)
            self.action_queue.clear()
            choice = self.unstick.next_recovery_choice(
                self.prober.get_effective_keys() or self.parsed_brief.suggested_keys
            )
        # 4. Execute queued Action Chunk from BackgroundCoach
        elif self.action_queue:
            choice = self.action_queue.popleft()
        # 5. Maintain active Coach plan with real-time motion hotspot aim-assist for mouse games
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
