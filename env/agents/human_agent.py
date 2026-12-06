"""Interactive human agent for the project Tien Len environment."""

from rlcard.utils.utils import print_card

from ..tienlen import card_strength, cards_from_strings


SUIT_SYMBOLS = {
    "S": "♠",
    "C": "♣",
    "D": "♦",
    "H": "♥",
}


class TienLenHumanAgent:
    def __init__(self, num_actions):
        self.num_actions = num_actions
        self.use_raw = True

    def step(self, state):
        raw_obs = state["raw_obs"]
        legal_actions = state.get("raw_legal_actions")
        legal_ids = state["legal_actions"]
        if legal_actions is None or len(legal_actions) != len(legal_ids):
            raise ValueError(
                "Tien Len state must provide raw_legal_actions aligned with "
                "legal_actions"
            )
        if not legal_actions:
            raise ValueError("Tien Len state has no legal actions")

        self._print_state(raw_obs, state.get("action_record", []), legal_actions)
        while True:
            choice = input("Choose an action number: ")
            try:
                action_index = int(choice)
            except ValueError:
                print("Enter a number from the legal-action list.")
                continue
            if 0 <= action_index < len(legal_actions):
                return legal_actions[action_index]
            print("That action number is not in the legal-action list.")

    def eval_step(self, state):
        return self.step(state), {}

    @staticmethod
    def _print_state(raw_obs, action_record, legal_actions):
        current_player = raw_obs["current_player"]
        print("\n========== Tien Len ==========")
        print("You are Player {}".format(current_player))
        hand = cards_from_strings(raw_obs["hand"])
        hand.sort(key=card_strength)
        print("Your hand:")
        print_card(hand)
        if "3S" in raw_obs["hand"] and not raw_obs["played_cards"]:
            print("Opening rule: your first play must include 3♠.")

        print("Cards remaining:")
        for player_id, count in enumerate(raw_obs["num_cards"]):
            if player_id != current_player:
                print("  Player {}: {}".format(player_id, count))

        print("Current trick:")
        if raw_obs["current_trick"]:
            print_card(cards_from_strings(raw_obs["current_trick"]))
        else:
            print("(none)")
        print("Played cards: {}".format(
            " ".join(
                TienLenHumanAgent._format_card(card)
                for card in raw_obs["played_cards"]
            ) or "(none)"
        ))

        if action_record:
            print("Recent actions:")
            for player_id, action in action_record[-12:]:
                print(
                    "  Player {}: {}".format(
                        player_id, TienLenHumanAgent._format_action(action)
                    )
                )

        print("Legal actions:")
        for index, action in enumerate(legal_actions):
            print(
                "  {}: {}".format(
                    index, TienLenHumanAgent._format_action(action)
                )
            )

    @staticmethod
    def _format_action(action):
        if action == "PASS":
            return action
        if ":" not in action:
            return TienLenHumanAgent._format_card(action)

        kind, value = action.split(":", 1)
        if kind in ("PAIR", "TRIPLE") and ":" in value:
            rank, suits = value.split(":", 1)
            if suits and all(suit in SUIT_SYMBOLS for suit in suits):
                cards = [
                    TienLenHumanAgent._format_card(rank + suit)
                    for suit in suits
                ]
                return "{} {}".format(kind, ", ".join(cards))
        if kind == "BOMB":
            return "{} {}".format(kind, TienLenHumanAgent._format_rank(value))
        if kind in ("STRAIGHT", "DOUBLE") and "-" in value:
            start_rank, length = value.rsplit("-", 1)
            return "{} {}-{}".format(
                kind, TienLenHumanAgent._format_rank(start_rank), length
            )
        return action

    @staticmethod
    def _format_card(card):
        if len(card) < 2 or card[-1] not in SUIT_SYMBOLS:
            return card
        return "{}{}".format(
            TienLenHumanAgent._format_rank(card[:-1]), SUIT_SYMBOLS[card[-1]]
        )

    @staticmethod
    def _format_rank(rank):
        return "10" if rank == "T" else rank
