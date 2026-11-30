import io
import os
import sys
import time
from dataclasses import dataclass
from typing import Any, Dict

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from agents.async_coach import BackgroundCoach
from agents.gga_hybrid_agent import HybridGGAAgent
from agents.motion_tracker import MotionTracker
from agents.specialists import VisualSpecialistRouter


def _img_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr.astype(np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


@dataclass
class DummyObs:
    image: bytes
    elapsed_s: float
    info: Dict[str, Any]


@dataclass
class DummyAction:
    tool: str
    params: dict


class DummyProcessor:
    def apply_chat_template(self, messages, add_generation_prompt=True):
        return "prompt"

    def __call__(self, text=None, images=None, return_tensors="pt"):
        class DummyInputs(dict):
            def to(self, device):
                return self

        import types

        fake_ids = types.SimpleNamespace(shape=(1, 4))
        return DummyInputs({"input_ids": fake_ids})

    def decode(self, tokens, skip_special_tokens=True):
        return 'click","params":{"x":400,"y":400}}'


class DummyModel:
    device = "cpu"

    def generate(self, **kwargs):
        return np.zeros((1, 10), dtype=np.int64)


def test_asteroid_capitalist_specialist_tracks_red_boss():
    router = VisualSpecialistRouter()
    arr = np.zeros((128, 128, 3), dtype=np.uint8)
    # Place red boss silhouette on the left side (x ~ 20..35, y ~ 20..40)
    arr[20:40, 20:35] = [230, 30, 30]
    frame = Image.fromarray(arr)

    act = router.act(
        frame=frame,
        description="Destroy the boss in Asteroid Capitalist.",
        controls="ArrowLeft, ArrowRight, Space",
        turn_count=6,
        elapsed_s=1.0,
        suggested_keys=["ArrowLeft", "ArrowRight", "Space"],
    )
    assert act is not None
    assert act["tool"] == "sequence"
    keys = act["params"]["steps"][0]["keys"]
    assert "ArrowLeft" in keys and "Space" in keys
    assert act["params"]["steps"][0]["x"] < 400


def test_offline_specialist_detects_obstacle():
    router = VisualSpecialistRouter()
    # Clean frame first
    arr1 = np.full((128, 128, 3), 240, dtype=np.uint8)
    router.act(
        frame=Image.fromarray(arr1),
        description="Jump over obstacles in Off-Line.",
        controls="Space",
        turn_count=4,
        elapsed_s=0.5,
        suggested_keys=["Space"],
    )
    # Obstacle enters foreground sensor band (y in 52..76 of 96x96 -> ~70..100 of 128x128)
    arr2 = arr1.copy()
    arr2[72:96, 36:58] = [10, 10, 10]
    act = router.act(
        frame=Image.fromarray(arr2),
        description="Jump over obstacles in Off-Line.",
        controls="Space",
        turn_count=5,
        elapsed_s=0.6,
        suggested_keys=["Space"],
    )
    assert act is not None
    assert act["tool"] == "press_key"
    assert act["params"]["key"] == "Space"


def test_unknown_game_delegates_to_coach():
    router = VisualSpecialistRouter()
    arr = np.zeros((96, 96, 3), dtype=np.uint8)
    act = router.act(
        frame=Image.fromarray(arr),
        description="Mystery Dungeon Puzzle",
        controls="w, a, s, d",
        turn_count=10,
        elapsed_s=2.0,
        suggested_keys=["w", "a", "s", "d"],
    )
    assert act is None


def test_motion_tracker_relocation_and_scene_cut():
    mt = MotionTracker(grid_size=8, scene_cut_threshold=45.0)
    f0 = np.zeros((64, 64, 3), dtype=np.uint8)
    mt.update(Image.fromarray(f0))

    f1 = np.zeros((64, 64, 3), dtype=np.uint8)
    f1[10:22, 10:22] = 160
    mt.update(Image.fromarray(f1))
    t0 = time.time() - 0.5

    f2 = np.zeros((64, 64, 3), dtype=np.uint8)
    f2[10:22, 42:54] = 220
    mt.update(Image.fromarray(f2))

    reloc = mt.relocate_point(300, 300, prompt_t=t0)
    assert reloc is not None
    assert reloc[0] > 300  # shifted right with moving hotspot

    # Now trigger a full-screen scene cut
    f3 = np.full((64, 64, 3), 255, dtype=np.uint8)
    mt.update(Image.fromarray(f3))
    assert mt.relocate_point(300, 300, prompt_t=t0) is None


def test_coach_parse_multi_step_chunk():
    raw = '{"tool":"sequence","params":{"steps":[{"keys":["ArrowLeft","Space"],"duration_ms":100},{"keys":["ArrowRight","Space"],"duration_ms":100}]}}'
    chunk = BackgroundCoach._parse_plan(raw)
    assert chunk is not None
    assert len(chunk) == 2
    assert chunk[0]["params"]["steps"][0]["keys"] == ["ArrowLeft", "Space"]


def test_hybrid_agent_v9_fast_step_and_reset():
    agent = HybridGGAAgent(
        model=DummyModel(),
        processor=DummyProcessor(),
        action_cls=DummyAction,
        reflex_interval_s=0.0,
    )
    try:
        arr = np.zeros((128, 128, 3), dtype=np.uint8)
        arr[20:40, 90:110] = [230, 20, 20]
        raw_img = _img_bytes(arr)

        for i in range(1, 10):
            obs = DummyObs(
                image=raw_img,
                elapsed_s=i * 0.1,
                info={
                    "width": 640,
                    "height": 480,
                    "description": "Asteroid Capitalist shooter",
                    "controls": "ArrowLeft, ArrowRight, Space",
                },
            )
            action = agent.step(obs)
            assert action.tool in ("click", "move", "press_key", "sequence")
            assert agent.thought_s < 0.1

        assert agent.specialist_hits >= 5

        # Simulate new game reset (elapsed_s drops)
        obs2 = DummyObs(
            image=raw_img,
            elapsed_s=0.05,
            info={
                "width": 640,
                "height": 480,
                "description": "Unknown Puzzle Game",
                "controls": "Mouse click",
            },
        )
        agent.step(obs2)
        assert agent.turn_count == 1
        assert agent.specialist.detected_game is None
    finally:
        agent.coach.stop()


def test_fast_vision_kernel_hud_and_red_target():
    from agents.jax_vision import FastVisionKernel

    vk = FastVisionKernel()
    f1 = np.zeros((96, 96, 3), dtype=np.uint8)
    vk.process(Image.fromarray(f1))

    f2 = np.zeros((96, 96, 3), dtype=np.uint8)
    # Change top HUD score bar + add red target in upper playfield
    f2[:8, :40] = [255, 255, 255]
    f2[20:35, 60:75] = [230, 20, 20]
    m = vk.process(Image.fromarray(f2))

    assert m["hud_diff"] > 20.0
    assert m["red_count"] > 10
    assert m["red_target"][0] > 550


def test_adaptive_timing_gate():
    from agents.timing_gate import AdaptiveTimingGate

    gate = AdaptiveTimingGate(switch_threshold=0.25, max_hold_s=1.2)
    # First turn without active plan -> must query
    assert gate.should_query(now_s=0.1, mean_diff=0.0, hud_diff=0.0, has_active_plan=False, specialist_active=False)
    # Static frame right after -> skip
    assert not gate.should_query(now_s=0.2, mean_diff=0.1, hud_diff=0.0, has_active_plan=True, specialist_active=False)
    # Sudden HUD score change -> urgent query
    assert gate.should_query(now_s=0.3, mean_diff=1.0, hud_diff=10.0, has_active_plan=True, specialist_active=False)
    # Specialist active -> always skip
    assert not gate.should_query(now_s=2.0, mean_diff=30.0, hud_diff=20.0, has_active_plan=True, specialist_active=True)


def test_alpha_evolve_uct():
    import json
    from agents.evolution_uct import AlphaEvolveUCT

    uct = AlphaEvolveUCT()
    a1 = json.dumps({"tool": "sequence", "params": {"steps": [{"keys": ["ArrowRight"], "buttons": [], "x": 500, "y": 500, "duration_ms": 0}]}})
    a2 = json.dumps({"tool": "sequence", "params": {"steps": [{"keys": ["Space"], "buttons": [], "x": 500, "y": 500, "duration_ms": 0}]}})

    uct.record(a1, mean_diff=8.0, hud_diff=5.0, dx=40, dy=0)
    uct.record(a2, mean_diff=4.0, hud_diff=10.0, dx=0, dy=-10)

    macro = uct.evolve_macro()
    assert macro is not None
    assert set(macro["params"]["steps"][0]["keys"]) == {"ArrowRight", "Space"}
    assert "Genie best=" in uct.get_genie_summary()
    picked = uct.select_action(["ArrowRight", "Space"])
    assert picked["tool"] == "sequence"


def test_control_prober_discovers_effective_key():
    from agents.control_prober import ControlProber

    prober = ControlProber(max_probes=5, effect_threshold=2.0)
    assert prober.should_probe(turn_count=5, specialist_active=False)
    a1 = prober.next_probe(["z", "x"])
    assert a1["params"]["key"] == "z"
    prober.observe_outcome(mean_diff=0.2, hud_diff=0.0)

    a2 = prober.next_probe(["z", "x"])
    assert a2["params"]["key"] == "x"
    prober.observe_outcome(mean_diff=12.0, hud_diff=3.0)

    assert prober.get_effective_keys() == ["x"]
    assert "x(+" in prober.get_summary()


def test_smart_unstick_loop_detection_and_turn_based():
    from agents.smart_unstick import SmartUnstick

    su = SmartUnstick(diff_threshold=1.5, unstick_turns_threshold=10, unstick_seconds_threshold=1.5)
    f_a = np.zeros((64, 64, 3), dtype=np.uint8)
    f_b = np.zeros((64, 64, 3), dtype=np.uint8)
    f_b[10:30, 10:30] = 200  # High diff between A and B so stagnant_turns stays 0

    for i in range(8):
        img = Image.fromarray(f_a if i % 2 == 0 else f_b)
        su.observe(img, "move", elapsed_s=i * 0.1)

    assert su.loop_detected is True
    assert su.is_stuck(elapsed_s=0.8, is_turn_based=False) is True
    # Turn-based games tolerate oscillation without spamming unstick
    assert su.is_stuck(elapsed_s=0.8, is_turn_based=True) is False


def test_cavebots_and_offline_keyword_detection():
    r1 = VisualSpecialistRouter()
    assert r1.detect_game("Dig through rocks and collect gems", "WASD") == "cavebots"
    r2 = VisualSpecialistRouter()
    assert r2.detect_game("Avoid spikes on the track and dash", "Space") == "off_line"


def test_visual_grid_overlay_does_not_mutate_input():
    from agents.visual_grid import VisualGridOverlay

    grid = VisualGridOverlay(divisions=4)
    arr = np.zeros((128, 128, 3), dtype=np.uint8)
    orig = Image.fromarray(arr)
    annotated = grid.annotate(orig)
    assert annotated.size == orig.size
    assert np.asarray(orig).sum() == 0
    assert np.asarray(annotated).sum() > 0


def test_brief_parser_genre_classification():
    from agents.brief_parser import BriefParser

    p1 = BriefParser.parse("Shoot the boss spacecraft", "Arrow keys + Space")
    assert p1.genre == "arcade_shooter"
    p2 = BriefParser.parse("Match 3 tiles using mouse clicks", "Mouse click")
    assert p2.genre == "puzzle_mouse"


def test_alpha_evolve_map_elites_niches():
    import json
    from agents.evolution_uct import AlphaEvolveUCT

    uct = AlphaEvolveUCT()
    uct.record(json.dumps({"tool": "click", "params": {"x": 500, "y": 500}}), mean_diff=8.0, hud_diff=4.0)
    uct.record(json.dumps({"tool": "sequence", "params": {"steps": [{"keys": ["a", "Space"]}]}}), mean_diff=10.0, hud_diff=5.0)
    assert "mouse_action" in uct.niches
    assert "combo_macro" in uct.niches




