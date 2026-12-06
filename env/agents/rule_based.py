"""A deterministic rule-based agent for the project Tien Len environment."""

from ..tienlen import classify_action, cards_from_strings, resolve_action


class TienLenRuleBasedAgent:
    def __init__(self, num_actions):
        self.num_actions = num_actions
        self.use_raw = False

    def step(self, state):
        action_id, _ = self._select_action(state)
        return action_id

    def eval_step(self, state):
        action_id, legal_actions = self._select_action(state)
        info = {
            "probs": {
                action: float(candidate_id == action_id)
                for candidate_id, action in legal_actions
            }
        }
        return action_id, info

    def _select_action(self, state):
        legal_ids = list(state["legal_actions"].keys())
        raw_actions = state.get("raw_legal_actions")
        if raw_actions is None or len(raw_actions) != len(legal_ids):
            raise ValueError(
                "Tien Len state must provide raw_legal_actions aligned with "
                "legal_actions"
            )
        if not legal_ids:
            raise ValueError("Tien Len state has no legal actions")

        legal_actions = list(zip(legal_ids, raw_actions))
        raw_obs = state["raw_obs"]
        hand = cards_from_strings(raw_obs["hand"])
        hand_strings = set(raw_obs["hand"])
        current_player = raw_obs["current_player"]
        opponent_counts = [
            count
            for player_id, count in enumerate(raw_obs["num_cards"])
            if player_id != current_player
        ]
        fewest_opponent_cards = min(opponent_counts)
        is_leading = "PASS" not in raw_actions
        opening = "3S" in hand_strings and not raw_obs["played_cards"]

        best_id = None
        best_score = float("-inf")
        for action_id, action in legal_actions:
            cards = resolve_action(hand, action)
            if action != "PASS" and not cards:
                raise ValueError(
                    "Environment supplied unresolvable legal action {!r}".format(
                        action
                    )
                )
            kind = classify_action(action, cards)
            score = self._score_action(
                action,
                cards,
                kind,
                len(hand),
                is_leading,
                opening,
                fewest_opponent_cards,
            )
            if score > best_score:
                best_id = action_id
                best_score = score

        return best_id, legal_actions

    @staticmethod
    def _score_action(
        action,
        cards,
        kind,
        hand_size,
        is_leading,
        opening,
        fewest_opponent_cards,
    ):
        if action == "PASS":
            return 0

        rank_values = [card.rank_value for card in cards]
        rank_cost = sum(rank_values) * 0.5 + max(rank_values) * 0.5
        finishing_bonus = 1000 if len(cards) == hand_size else 0

        if is_leading:
            score = len(cards) * 100 - rank_cost
            if kind == "bomb":
                score -= 20
            if opening and any(str(card) == "3S" for card in cards):
                score += 1
            return score + finishing_bonus

        urgency_bonus = 0
        if fewest_opponent_cards == 1:
            urgency_bonus = 8
        elif fewest_opponent_cards <= 2:
            urgency_bonus = 5
        elif fewest_opponent_cards <= 4:
            urgency_bonus = 1

        response_cost = (
            sum(rank_values) * 0.25
            + max(rank_values) * 0.25
            + (5 if kind == "bomb" else 0)
        )
        return 1.5 + urgency_bonus - response_cost + finishing_bonus
