import json
import threading
import time
from typing import Any, List, Optional, Tuple
from PIL import Image


START_PREFIX = '{"tool":"'

COACH_RULES = """You are the strategic Coach for a real-time browser game agent (SIMA-2 style).
The fast reflex actor executes your action immediately without pausing the game.
Goal: achieve the highest score described in the brief. Reply with ONE valid JSON action (or a multi-step sequence):

{"tool":"click","params":{"x":500,"y":500}}
    left click at x, y
{"tool":"move","params":{"x":500,"y":500}}
    move the pointer to x, y without clicking
{"tool":"press_key","params":{"key":"Space"}}
    press a key once
{"tool":"sequence","params":{"steps":[{"keys":["ArrowLeft","Space"],"buttons":["left"],"x":500,"y":500,"duration_ms":0}]}}
    hold multiple keys simultaneously (e.g. dodge + fire) and/or mouse button at x, y until the next action

Coordinates are on a 0-999 grid: x from 0 (left) to 999 (right), y from 0 (top) to 999 (bottom).
Prefer "sequence" with simultaneous keys (movement + fire/jump) and duration_ms=0 for action/arcade games.
If a menu, title screen, or game-over screen is visible, click Start/Play/Retry or press Space/Enter."""


class BackgroundCoach:
    """Asynchronous VLM Coach running Gemma 4 31B in a background daemon thread."""

    def __init__(self, model: Any, processor: Any, max_new_tokens: int = 80):
        self.model = model
        self.processor = processor
        self.max_new_tokens = max_new_tokens

        self._lock = threading.Lock()
        self._new_obs_event = threading.Event()
        self._pending: Optional[Tuple[Image.Image, Optional[Image.Image], str, int, float]] = None
        self._epoch: int = 0
        self._latest_plan: Optional[List[dict]] = None
        self._latest_prompt_t: float = 0.0
        self._update_id: int = 0
        self.coach_updates: int = 0
        self.last_inference_s: float = 0.0
        self._stopped = False

        self._thread = threading.Thread(target=self._worker, name="Gemma4Coach", daemon=True)
        self._thread.start()

    def reset(self) -> None:
        with self._lock:
            self._epoch += 1
            self._pending = None
            self._latest_plan = None
            self._latest_prompt_t = 0.0
            self.coach_updates = 0

    def stop(self) -> None:
        self._stopped = True
        self._new_obs_event.set()

    def submit_observation(
        self, frame: Image.Image, user_text: str, prev_frame: Optional[Image.Image] = None
    ) -> None:
        """Non-blocking: replaces any unconsumed frame with the freshest one (+ Astra prev_frame)."""
        now = time.time()
        with self._lock:
            self._pending = (
                frame.copy(),
                prev_frame.copy() if prev_frame is not None else None,
                user_text,
                self._epoch,
                now,
            )
        self._new_obs_event.set()

    def get_latest_plan(self) -> Tuple[Optional[List[dict]], int, float]:
        """Non-blocking: returns (latest_action_chunk, update_id, prompt_timestamp)."""
        with self._lock:
            if self._latest_plan is None:
                return None, self._update_id, self._latest_prompt_t
            return list(self._latest_plan), self._update_id, self._latest_prompt_t

    @staticmethod
    def _parse_plan(raw_reply: str) -> Optional[List[dict]]:
        try:
            parsed = json.JSONDecoder().raw_decode(raw_reply)[0]
            if isinstance(parsed, dict) and "tool" in parsed:
                # Expand multi-step sequence into an action chunk if duration_ms > 0
                if parsed["tool"] == "sequence":
                    steps = parsed.get("params", {}).get("steps", [])
                    if isinstance(steps, list) and len(steps) > 1:
                        return [
                            {"tool": "sequence", "params": {"steps": [step]}}
                            for step in steps[:4]
                            if isinstance(step, dict)
                        ]
                return [parsed]
            if isinstance(parsed, list):
                valid = [item for item in parsed[:4] if isinstance(item, dict) and "tool" in item]
                return valid or None
        except (ValueError, TypeError, KeyError, AttributeError):
            pass
        return None

    def _infer(
        self, frame: Image.Image, prev_frame: Optional[Image.Image], user_text: str
    ) -> Optional[List[dict]]:
        if prev_frame is not None:
            content = [
                {"type": "image"},
                {"type": "image"},
                {"type": "text", "text": f"[Astra Temporal Stream: Image 1 = ~0.5s ago, Image 2 = NOW (use Image 2 0-999 coords)]\n{user_text}"},
            ]
            images = [prev_frame, frame]
        else:
            content = [{"type": "image"}, {"type": "text", "text": user_text}]
            images = [frame]

        messages = [
            {"role": "system", "content": [{"type": "text", "text": COACH_RULES}]},
            {"role": "user", "content": content},
        ]
        prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True) + START_PREFIX
        inputs = self.processor(text=prompt, images=images, return_tensors="pt").to(self.model.device)
        reply = self.model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
            prompt_lookup_num_tokens=20,
        )
        raw_reply = START_PREFIX + self.processor.decode(
            reply[0, inputs["input_ids"].shape[1] :],
            skip_special_tokens=True,
        )
        return self._parse_plan(raw_reply)

    def _worker(self) -> None:
        while not self._stopped:
            self._new_obs_event.wait(timeout=0.5)
            self._new_obs_event.clear()
            if self._stopped:
                break

            with self._lock:
                item = self._pending
                self._pending = None

            if item is None:
                continue

            frame, prev_frame, user_text, epoch, prompt_t = item
            t0 = time.time()
            try:
                plan = self._infer(frame, prev_frame, user_text)
            except Exception:
                plan = None
            elapsed = time.time() - t0

            if plan is not None:
                with self._lock:
                    if epoch == self._epoch:
                        self._latest_plan = plan
                        self._latest_prompt_t = prompt_t
                        self._update_id += 1
                        self.coach_updates += 1
                        self.last_inference_s = elapsed
