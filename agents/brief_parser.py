import re
from dataclasses import dataclass, field
from typing import List


@dataclass
class ParsedBrief:
    description: str
    controls_raw: str
    suggested_keys: List[str] = field(default_factory=list)
    uses_mouse: bool = False
    needs_start_click: bool = False
    hint_text: str = ""
    genre: str = "general"
    genre_directive: str = ""


class BriefParser:
    """Extracts actionable control hints and genre strategy from GGA game brief and controls."""

    KEY_PATTERNS = [
        (r"\b(arrow\s*keys?|arrows)\b", ["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"]),
        (r"\b(wasd|w/a/s/d)\b", ["w", "a", "s", "d"]),
        (r"\b(space|spacebar)\b", ["Space"]),
        (r"\b(enter|return)\b", ["Enter"]),
        (r"\b(shift)\b", ["Shift"]),
        (r"\b(escape|esc)\b", ["Escape"]),
        (r"\b(left)\b", ["ArrowLeft"]),
        (r"\b(right)\b", ["ArrowRight"]),
        (r"\b(up|jump)\b", ["ArrowUp", "Space"]),
        (r"\b(down|duck|crouch)\b", ["ArrowDown"]),
    ]

    MOUSE_PATTERN = re.compile(r"\b(mouse|click|aim|drag|pointer|cursor|tap)\b", re.IGNORECASE)
    START_PATTERN = re.compile(r"\b(start|play|begin|continue|retry|restart|menu)\b", re.IGNORECASE)

    GENRE_DIRECTIVES = {
        "arcade_shooter": "Strategy: dodge incoming hazards while holding fire; use simultaneous movement+fire sequence.",
        "runner_platformer": "Strategy: time jumps early before obstacles/gaps; avoid holding opposite keys.",
        "turn_based": "Strategy: turn-based game — pick one deliberate move/attack/interact per turn, avoid random spam.",
        "puzzle_mouse": "Strategy: use the coordinate grid (0-999) to click exact UI buttons, tiles, or targets.",
        "general": "Strategy: observe what changed after your last action and exploit high-reward controls.",
    }

    @classmethod
    def _detect_genre(cls, combined: str, uses_mouse: bool) -> str:
        if re.search(r"\b(turn-based|roguelike|dungeon|blarg|chess|rpg|tactical)\b", combined):
            return "turn_based"
        if re.search(r"\b(shoot|shooter|laser|bullet|spaceship|asteroid|enemy|enemies|boss)\b", combined):
            return "arcade_shooter"
        if re.search(r"\b(jump|runner|obstacle|platform|spike|dash|runner)\b", combined):
            return "runner_platformer"
        if uses_mouse or re.search(r"\b(puzzle|match|card|tile|click|tower|build|upgrade)\b", combined):
            return "puzzle_mouse"
        return "general"

    @classmethod
    def parse(cls, description: str, controls: str) -> ParsedBrief:
        desc = (description or "").strip()
        ctrl = (controls or "").strip()
        combined = f"{desc} {ctrl}".lower()

        keys: List[str] = []
        for pattern, mapped in cls.KEY_PATTERNS:
            if re.search(pattern, combined, re.IGNORECASE):
                for k in mapped:
                    if k not in keys:
                        keys.append(k)

        # Single-letter key mentions like "press E" or "Z/X"
        for m in re.finditer(r"\b([a-z0-9])\b", ctrl, re.IGNORECASE):
            ch = m.group(1).lower()
            if ch not in keys and ch in "abcdefghijklmnopqrstuvwxyz0123456789":
                keys.append(ch)

        if not keys:
            keys = ["Space", "ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "Enter"]

        uses_mouse = bool(cls.MOUSE_PATTERN.search(combined))
        needs_start = bool(cls.START_PATTERN.search(combined))
        genre = cls._detect_genre(combined, uses_mouse)
        genre_directive = cls.GENRE_DIRECTIVES[genre]

        hint_parts = [f"Genre: {genre}", f"Key candidates: {', '.join(keys[:10])}"]
        if uses_mouse:
            hint_parts.append("Mouse/click supported")
        if needs_start:
            hint_parts.append("If on menu/title screen, click Play/Start or press Space/Enter")

        return ParsedBrief(
            description=desc,
            controls_raw=ctrl,
            suggested_keys=keys,
            uses_mouse=uses_mouse,
            needs_start_click=needs_start,
            hint_text=" | ".join(hint_parts),
            genre=genre,
            genre_directive=genre_directive,
        )
