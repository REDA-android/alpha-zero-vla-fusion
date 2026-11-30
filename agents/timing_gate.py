class AdaptiveTimingGate:
    """Quantum-inspired / linear Timing Gate deciding when to query the heavy VLM Coach.

    Saves GPU cycles during steady-state action holds and triggers urgent Coach
    queries on scene cuts, HUD score changes, or high uncertainty.
    """

    def __init__(self, switch_threshold: float = 0.25, max_hold_s: float = 1.2) -> None:
        self.switch_threshold = switch_threshold
        self.max_hold_s = max_hold_s
        self.last_query_t: float = -10.0
        self.action_streak: int = 0
        self.queries_sent: int = 0
        self.queries_skipped: int = 0

    def reset(self) -> None:
        self.last_query_t = -10.0
        self.action_streak = 0
        self.queries_sent = 0
        self.queries_skipped = 0

    def should_query(
        self,
        now_s: float,
        mean_diff: float,
        hud_diff: float,
        has_active_plan: bool,
        specialist_active: bool,
    ) -> bool:
        if specialist_active:
            self.queries_skipped += 1
            return False

        if not has_active_plan:
            self.last_query_t = now_s
            self.action_streak = 0
            self.queries_sent += 1
            return True

        repeat_age = max(0.0, now_s - self.last_query_t)
        self.action_streak += 1

        # Linear gating score (scene entropy + HUD reward signal + staleness)
        urgency = (
            0.018 * min(mean_diff, 50.0)
            + 0.06 * min(hud_diff, 20.0)
            + 0.30 * min(repeat_age / self.max_hold_s, 1.5)
        )

        if urgency >= self.switch_threshold or repeat_age >= self.max_hold_s:
            self.last_query_t = now_s
            self.action_streak = 0
            self.queries_sent += 1
            return True

        self.queries_skipped += 1
        return False
