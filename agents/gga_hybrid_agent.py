import io
import json
import time
from typing import Any, Optional
from PIL import Image

from agents.brief_parser import BriefParser, ParsedBrief
from agents.smart_unstick import SmartUnstick


START_PREFIX = '{"tool":"'

RULES = """You play a real-time browser game from screenshots. The game keeps running while you decide.
Goal: achieve the highest score described in the brief. Reply with ONE valid JSON action:

{"tool":"click","params":{"x":500,"y":500}}
    left click at x, y
{"tool":"move","params":{"x":500,"y":500}}
    move the pointer to x, y without clicking
{"tool":"press_key","params":{"key":"Space"}}
    press a key once
{"tool":"sequence","params":{"steps":[{"keys":["w","a"],"buttons":["left"],"x":500,"y":500,"duration_ms":0}]}}
    keep these keys and the left mouse button down, with the pointer at x, y, until your next action
    (keys or buttons may be empty lists)

Coordinates are on a 0-999 grid over the image: x from 0 (left) to 999 (right), y from 0 (top) to 999 (bottom).
Prefer "sequence" with duration_ms=0 for smooth continuous movement/steering/shooting.
If a menu, title screen, or game-over screen is visible, click the Start/Play/Retry button or press Space/Enter."""


def to_pixels(params: dict, width: int, height: int) -> dict:
    out = json.loads(json.dumps(params))
    for target in [out, *out.get("steps", [])]:
        if "x" in target and "y" in target:
            target["x"] = min(max(int(target["x"]), 0), 999) * (width - 1) // 999
            target["y"] = min(max(int(target["y"]), 0), 999) * (height - 1) // 999
    return out


class HybridGGAAgent:
    """Hybrid Gemma 4 31B + BriefParser + SmartUnstick real-time gaming agent."""

    def __init__(self, model: Any, processor: Any, action_cls: Any, reply_seconds: float = 0.0):
        self.model = model
        self.processor = processor
        self.action_cls = action_cls
        self.reply_seconds = reply_seconds

        self.last_action: str = "none"
        self.last_elapsed: float = float("inf")
        self.thought_s: float = 0.0
        self.turn_count: int = 0
        self.parsed_brief: Optional[ParsedBrief] = None
        self.unstick = SmartUnstick(diff_threshold=1.5, unstick_threshold=3, history_len=8)

    def _reset_game(self, obs: Any) -> None:
        self.last_action = "none"
        self.turn_count = 0
        self.unstick.reset()
        self.parsed_brief = BriefParser.parse(
            obs.info.get("description", ""),
            obs.info.get("controls", ""),
        )

    def _build_action(self, choice: dict, width: int, height: int) -> Any:
        tool = choice["tool"]
        params = to_pixels(choice.get("params", {}), width, height)
        return self.action_cls(tool, params)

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

        diff = self.unstick.observe(frame, self.last_action)

        # Fast-reflex recovery when screen is completely frozen for 4+ turns
        if self.unstick.stagnant_turns >= 4:
            choice = self.unstick.next_recovery_choice(self.parsed_brief.suggested_keys)
            self.last_action = json.dumps(choice)
            self.thought_s = time.time() - start
            return self._build_action(choice, obs.info["width"], obs.info["height"])

        feedback = self.unstick.get_feedback_summary()
        user_text = (
            f"Brief: {self.parsed_brief.description}\n"
            f"Controls: {self.parsed_brief.controls_raw}\n"
            f"Hints: {self.parsed_brief.hint_text}\n"
            f"Screen diff: {diff:.1f} | {feedback}\n"
            f"Previous action: {self.last_action}\n"
            "Your action:"
        )

        messages = [
            {"role": "system", "content": [{"type": "text", "text": RULES}]},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": user_text}]},
        ]
        prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True) + START_PREFIX
        inputs = self.processor(text=prompt, images=[frame], return_tensors="pt").to(self.model.device)
        reply = self.model.generate(
            **inputs,
            max_new_tokens=64,
            do_sample=False,
            prompt_lookup_num_tokens=20,
        )
        raw_reply = START_PREFIX + self.processor.decode(
            reply[0, inputs["input_ids"].shape[1] :],
            skip_special_tokens=True,
        )
        self.last_action = raw_reply
        self.thought_s = time.time() - start

        if self.reply_seconds > self.thought_s:
            time.sleep(self.reply_seconds - self.thought_s)

        try:
            choice = json.JSONDecoder().raw_decode(raw_reply)[0]
            return self._build_action(choice, obs.info["width"], obs.info["height"])
        except (ValueError, TypeError, KeyError, AttributeError):
            fallback = self.unstick.next_recovery_choice(self.parsed_brief.suggested_keys)
            self.last_action = json.dumps(fallback)
            return self._build_action(fallback, obs.info["width"], obs.info["height"])
