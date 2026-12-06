from collections import OrderedDict
from copy import deepcopy
from itertools import combinations

import numpy as np

from rlcard.envs.env import Env
from rlcard.games.base import Card


RANKS = ["3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K", "A", "2"]
SUITS = ["S", "C", "D", "H"]
RANK_VALUE = {rank: index for index, rank in enumerate(RANKS)}
SUIT_VALUE = {suit: index for index, suit in enumerate(SUITS)}


class TienLenCard(Card):
    def __init__(self, suit, rank):
        super().__init__(suit, rank)

    def __str__(self):
        return self.rank + self.suit

    def get_index(self):
        return str(self)

    @property
    def rank_value(self):
        return RANK_VALUE[self.rank]

    @property
    def suit_value(self):
        return SUIT_VALUE[self.suit]


def init_deck():
    return [TienLenCard(suit, rank) for rank in RANKS for suit in SUITS]


def card_strength(card):
    return RANK_VALUE[card.rank] * 4 + SUIT_VALUE[card.suit]


def cards_from_strings(card_strings):
    suits = {s: SUIT_VALUE[s] for s in SUITS}
    cards = []
    for card_string in card_strings:
        rank = card_string[:-1]
        suit = card_string[-1]
        if rank in RANK_VALUE and suit in suits:
            cards.append(TienLenCard(suit, rank))
    return cards


class TienLenPlayer:
    def __init__(self, player_id):
        self.player_id = player_id
        self.hand = []


class TienLenDealer:
    def __init__(self, np_random):
        self.np_random = np_random
        self.deck = init_deck()
        self.shuffle()

    def shuffle(self):
        self.np_random.shuffle(self.deck)

    def deal_cards(self, player):
        for _ in range(13):
            player.hand.append(self.deck.pop())
        player.hand.sort(key=lambda card: card_strength(card))


class TienLenJudger:
    @staticmethod
    def judge_winner(players):
        winners = [player.player_id for player in players if not player.hand]
        return winners[0] if winners else None

    @staticmethod
    def get_payoffs(players, winner):
        if winner is None:
            return [0.0 for _ in players]
        return [1.0 if player.player_id == winner else -1.0 / 3.0 for player in players]


ACTION_LIST = ["PASS"]
ACTION_LIST.extend(str(card) for rank in RANKS for card in
                   [TienLenCard(suit, rank) for suit in SUITS])
ACTION_LIST.extend(
    "PAIR:{}:{}".format(rank, "".join(suits))
    for rank in RANKS
    for suits in combinations(SUITS, 2)
)
ACTION_LIST.extend(
    "TRIPLE:{}:{}".format(rank, "".join(suits))
    for rank in RANKS
    for suits in combinations(SUITS, 3)
)
ACTION_LIST.extend("BOMB:" + rank for rank in RANKS)
ACTION_LIST.extend(
    "STRAIGHT:%s-%d" % (RANKS[start], length)
    for length in range(3, 12)
    for start in range(12 - length + 1)
)
ACTION_LIST.extend(
    "DOUBLE:%s-%d" % (RANKS[start], length)
    for length in range(3, 7)
    for start in range(12 - length + 1)
)
ACTION_SPACE = OrderedDict((action, action_id)
                           for action_id, action in enumerate(ACTION_LIST))


def resolve_action(player_hand, action):
    if action == "PASS":
        return []

    hand = list(player_hand)
    if action.startswith("SINGLE:"):
        return []
    if ":" not in action:
        card = next((card for card in hand if str(card) == action), None)
        return [card] if card is not None else []

    kind, value = action.split(":", 1)
    if kind in ("PAIR", "TRIPLE", "BOMB"):
        count = {"PAIR": 2, "TRIPLE": 3, "BOMB": 4}[kind]
        if kind == "BOMB":
            cards = [card for card in hand if card.rank == value]
            return cards if len(cards) == count else []
        if ":" not in value:
            return []
        rank, suit_codes = value.split(":", 1)
        if rank not in RANK_VALUE or len(suit_codes) != count:
            return []
        if (len(set(suit_codes)) != count
                or any(suit not in SUIT_VALUE for suit in suit_codes)):
            return []
        cards_by_suit = {
            card.suit: card for card in hand if card.rank == rank
        }
        if any(suit not in cards_by_suit for suit in suit_codes):
            return []
        return [cards_by_suit[suit] for suit in suit_codes]

    if "-" not in value:
        return []
    start_rank, length_text = value.rsplit("-", 1)
    if start_rank not in RANK_VALUE:
        return []
    try:
        length = int(length_text)
    except ValueError:
        return []
    start = RANK_VALUE[start_rank]
    ranks = RANKS[start:start + length]
    if kind in ("STRAIGHT", "DOUBLE") and ("2" in ranks or start_rank not in RANKS[:12]):
        return []

    if kind == "STRAIGHT":
        result = []
        for rank in ranks:
            cards = [card for card in hand if card.rank == rank]
            if not cards:
                return []
            cards.sort(key=card_strength, reverse=True)
            result.append(cards[0])
        return result

    if kind == "DOUBLE":
        result = []
        for rank in ranks:
            cards = [card for card in hand if card.rank == rank]
            cards.sort(key=card_strength, reverse=True)
            if len(cards) < 2:
                return []
            result.extend(cards[:2])
        return result
    return []


def classify_cards(cards):
    if not cards:
        return None
    if len(cards) == 1:
        return "single"
    ranks = [card.rank for card in cards]
    counts = {rank: ranks.count(rank) for rank in set(ranks)}
    if len(counts) == 1:
        count = next(iter(counts.values()))
        if count == 2:
            return "pair"
        if count == 3:
            return "triple"
        if count == 4:
            return "bomb"

    if all(ranks.count(rank) == 1 for rank in ranks):
        values = sorted(RANK_VALUE[rank] for rank in ranks)
        if ("2" not in ranks
                and values == list(range(values[0], values[0] + len(values)))
                and len(values) >= 3):
            return "straight"
    return None


def classify_action(action, cards):
    kind = classify_cards(cards)
    if kind is not None:
        return kind
    if action.startswith("DOUBLE:"):
        ranks = [card.rank for card in cards]
        counts = {}
        for rank in ranks:
            counts[rank] = counts.get(rank, 0) + 1
        if len(counts) >= 3 and all(count == 2 for count in counts.values()):
            values = sorted(RANK_VALUE[rank] for rank in counts)
            if ("2" not in counts
                    and values == list(range(values[0], values[0] + len(values)))):
                return "double"
    return None


def action_strength(cards, kind):
    if kind == "straight":
        highest = max(cards, key=lambda card: card_strength(card))
        return highest.rank_value, highest.suit_value
    if kind == "double":
        highest_rank = max(RANK_VALUE[card.rank] for card in cards)
        highest_suit = max(SUIT_VALUE[card.suit] for card in cards
                           if card.rank == RANKS[highest_rank])
        return highest_rank, highest_suit
    if kind in ("pair", "triple", "bomb"):
        rank = cards[0].rank_value
        return rank, max(card.suit_value for card in cards)
    highest = max(cards, key=lambda card: card_strength(card))
    return highest.rank_value, highest.suit_value


def can_beat(last_cards, last_kind, cards, kind):
    if kind is None:
        return False
    if kind == "bomb":
        if last_kind == "bomb":
            return action_strength(cards, kind)[0] > action_strength(last_cards, last_kind)[0]
        return True
    if last_kind == "bomb":
        return False
    if kind != last_kind:
        return False
    if len(cards) != len(last_cards):
        return False
    return action_strength(cards, kind) > action_strength(last_cards, last_kind)


class TienLenRound:
    def __init__(self, dealer, players, np_random):
        self.dealer = dealer
        self.players = players
        self.np_random = np_random
        self.current_player = 0
        self.last_player = None
        self.last_cards = []
        self.played_cards = []
        self.last_kind = None
        self.pass_count = 0
        self.is_over = False
        self.winner = None
        self.must_include_three_spades = True
        self.history = []

    def get_legal_actions(self):
        hand = self.players[self.current_player].hand
        legal = []

        if self.must_include_three_spades:
            for action in ACTION_LIST:
                if action == "PASS":
                    continue
                cards = resolve_action(hand, action)
                if cards and any(str(card) == "3S" for card in cards):
                    legal.append(action)
            return legal

        if not self.last_cards:
            for action in ACTION_LIST:
                if action == "PASS":
                    continue
                cards = resolve_action(hand, action)
                if classify_action(action, cards):
                    legal.append(action)
            return legal

        for action in ACTION_LIST:
            if action == "PASS":
                continue
            cards = resolve_action(hand, action)
            kind = classify_action(action, cards)
            if can_beat(self.last_cards, self.last_kind, cards, kind):
                legal.append(action)
        legal.append("PASS")
        return legal

    def proceed_round(self, action):
        legal_actions = self.get_legal_actions()
        if action not in legal_actions:
            raise ValueError(
                "Illegal Tien Len action {!r}; legal actions are {}".format(
                    action, legal_actions
                )
            )
        player = self.players[self.current_player]
        if action == "PASS":
            self.pass_count += 1
            if self.pass_count >= self.players.__len__() - 1:
                self.last_cards = []
                self.last_kind = None
                self.pass_count = 0
                self.current_player = self.last_player
            else:
                self.current_player = (self.current_player + 1) % len(self.players)
            return

        cards = resolve_action(player.hand, action)
        kind = classify_action(action, cards)
        if not cards or kind is None:
            raise ValueError("Invalid Tien Len action: %s" % action)

        for card in cards:
            player.hand.remove(card)
        self.last_cards = cards
        self.played_cards.extend(cards)
        self.last_kind = kind
        self.last_player = self.current_player
        self.pass_count = 0
        self.must_include_three_spades = False

        if not player.hand:
            self.is_over = True
            self.winner = [self.current_player]
            return
        self.current_player = (self.current_player + 1) % len(self.players)

    def get_state(self, player_id):
        hand_strings = [str(card) for card in self.players[player_id].hand]
        state = {
            "hand": sorted(hand_strings, key=lambda text: card_strength(cards_from_strings([text])[0]),
                           reverse=True),
            "played_cards": [str(card) for card in self.played_cards],
            "current_trick": [str(card) for card in self.last_cards],
            "legal_actions": self.get_legal_actions(),
            "num_cards": [len(player.hand) for player in self.players],
            "current_player": self.current_player,
        }
        return state

class TienLenGame:
    def __init__(self, allow_step_back=False, num_players=4):
        self.allow_step_back = allow_step_back
        self.np_random = np.random.RandomState()
        self.num_players = num_players
        self.payoffs = [0.0 for _ in range(num_players)]
        self.history = []

    def configure(self, game_config):
        self.num_players = game_config.get("game_num_players", 4)

    def init_game(self):
        self.history = []
        self.payoffs = [0.0 for _ in range(self.num_players)]
        self.players = [TienLenPlayer(player_id) for player_id in range(self.num_players)]
        self.dealer = TienLenDealer(self.np_random)
        for player in self.players:
            self.dealer.deal_cards(player)

        self.round = TienLenRound(self.dealer, self.players, self.np_random)
        for player in self.players:
            if any(str(card) == "3S" for card in player.hand):
                self.round.current_player = player.player_id
                break
        state = self.get_state(self.round.current_player)
        return state, self.round.current_player

    def step(self, action):
        if action not in self.round.get_legal_actions():
            raise ValueError("Illegal Tien Len action: {!r}".format(action))
        if self.allow_step_back:
            self.history.append(deepcopy((self.dealer, self.players, self.round)))
        self.round.proceed_round(action)
        state = self.get_state(self.round.current_player)
        return state, self.round.current_player

    def step_back(self):
        if not self.allow_step_back:
            return False
        if not self.history:
            return False
        self.dealer, self.players, self.round = self.history.pop()
        return True

    def get_state(self, player_id):
        return self.round.get_state(player_id)

    def get_payoffs(self):
        return TienLenJudger.get_payoffs(self.players,
                                         TienLenJudger.judge_winner(self.players))

    def get_legal_actions(self):
        return self.round.get_legal_actions()

    def get_num_players(self):
        return self.num_players

    @staticmethod
    def get_num_actions():
        return len(ACTION_LIST)

    def get_player_id(self):
        return self.round.current_player

    def is_over(self):
        return self.round.is_over


class TienLenEnv(Env):
    def __init__(self, config):
        self.name = "tienlen"
        self.default_game_config = {"game_num_players": 4}
        self.game = TienLenGame()
        super().__init__(config)
        self.state_shape = [[7, 52] for _ in range(self.num_players)]
        self.action_shape = [None for _ in range(self.num_players)]

    def _extract_state(self, state):
        obs = np.zeros((7, 52), dtype=int)
        all_cards = init_deck()
        card_index = {str(card): index for index, card in enumerate(all_cards)}
        for card_string in state["hand"]:
            obs[0, card_index[card_string]] = 1
        for card_string in state["played_cards"]:
            obs[1, card_index[card_string]] = 1
        for card_string in state["current_trick"]:
            obs[2, card_index[card_string]] = 1
        for player_id, num_cards in enumerate(state["num_cards"]):
            if num_cards > 0:
                obs[3 + player_id, 0] = num_cards

        legal_action_ids = self._get_legal_actions()
        extracted = {
            "obs": obs,
            "legal_actions": legal_action_ids,
            "raw_obs": state,
            "raw_legal_actions": [ACTION_LIST[action_id]
                                  for action_id in legal_action_ids.keys()],
            "action_record": self.action_recorder,
        }
        return extracted

    def _decode_action(self, action_id):
        legal_ids = self._get_legal_actions()
        if action_id in legal_ids:
            return ACTION_LIST[action_id]
        raise ValueError(
            "Illegal Tien Len action ID {!r}; legal action IDs are {}".format(
                action_id, list(legal_ids)
            )
        )

    def step(self, action, raw_action=False):
        decoded_action = action if raw_action else self._decode_action(action)
        if decoded_action not in self.game.get_legal_actions():
            raise ValueError("Illegal Tien Len action: {!r}".format(decoded_action))

        self.timestep += 1
        self.action_recorder.append((self.get_player_id(), decoded_action))
        next_state, player_id = self.game.step(decoded_action)
        return self._extract_state(next_state), player_id

    def step_back(self):
        if not self.allow_step_back:
            raise Exception(
                "Step back is off. To use step_back, please set "
                "allow_step_back=True in rlcard.make"
            )
        if not self.game.step_back():
            return False

        if self.action_recorder:
            self.action_recorder.pop()
        self.timestep = max(0, self.timestep - 1)
        player_id = self.get_player_id()
        return self.get_state(player_id), player_id

    def _get_legal_actions(self):
        legal_actions = self.game.get_legal_actions()
        return OrderedDict((ACTION_SPACE[action], None) for action in legal_actions)

    def get_payoffs(self):
        return np.array(self.game.get_payoffs())

    def get_perfect_information(self):
        return {
            "num_players": self.num_players,
            "hands": [[str(card) for card in player.hand] for player in self.game.players],
            "current_player": self.game.get_player_id(),
            "played_cards": [str(card) for card in self.game.round.last_cards],
            "all_played_cards": [str(card) for card in self.game.round.played_cards],
        }