import unittest

import rlcard

from env.tienlen import (
    ACTION_LIST,
    ACTION_SPACE,
    TienLenCard,
    TienLenGame,
    TienLenPlayer,
    can_beat,
    classify_action,
    init_deck,
    resolve_action,
)


class TienLenRulesTest(unittest.TestCase):
    def test_two_is_never_in_a_straight(self):
        hand = [
            TienLenCard("H", "2"),
            TienLenCard("H", "A"),
            TienLenCard("D", "A"),
            TienLenCard("H", "K"),
            TienLenCard("S", "K"),
            TienLenCard("C", "J"),
            TienLenCard("S", "J"),
            TienLenCard("H", "8"),
            TienLenCard("D", "8"),
            TienLenCard("S", "8"),
            TienLenCard("D", "4"),
        ]
        self.assertNotIn("STRAIGHT:K-3", ACTION_LIST)
        self.assertEqual(resolve_action(hand, "STRAIGHT:K-3"), [])

        two_ace_king = [
            TienLenCard("H", "2"),
            TienLenCard("H", "A"),
            TienLenCard("H", "K"),
        ]
        self.assertIsNone(classify_action("STRAIGHT:K-3", two_ace_king))

    def test_rank_and_suit_order(self):
        three_spades = TienLenCard("S", "3")
        three_clubs = TienLenCard("C", "3")
        two_spades = TienLenCard("S", "2")
        self.assertLess(three_spades.suit_value, three_clubs.suit_value)
        self.assertLess(three_clubs.rank_value, two_spades.rank_value)

    def test_pair_triple_and_bomb_resolution(self):
        player = TienLenPlayer(0)
        player.hand = [
            TienLenCard("S", "5"),
            TienLenCard("C", "5"),
            TienLenCard("D", "5"),
            TienLenCard("H", "5"),
        ]
        pair = resolve_action(player.hand, "PAIR:5")
        triple = resolve_action(player.hand, "TRIPLE:5")
        bomb = resolve_action(player.hand, "BOMB:5")
        self.assertEqual(len(pair), 2)
        self.assertEqual(classify_action("PAIR:5", pair), "pair")
        self.assertEqual(len(triple), 3)
        self.assertEqual(classify_action("TRIPLE:5", triple), "triple")
        self.assertEqual(len(bomb), 4)
        self.assertEqual(classify_action("BOMB:5", bomb), "bomb")

    def test_straight_and_consecutive_pair_resolution(self):
        player = TienLenPlayer(0)
        player.hand = [
            TienLenCard("S", "3"),
            TienLenCard("H", "4"),
            TienLenCard("D", "5"),
            TienLenCard("C", "6"),
            TienLenCard("S", "7"),
            TienLenCard("C", "3"),
            TienLenCard("D", "3"),
        ]
        straight = resolve_action(player.hand, "STRAIGHT:3-3")
        self.assertEqual([card.rank for card in straight], ["3", "4", "5"])
        self.assertEqual(classify_action("STRAIGHT:3-5", straight), "straight")

        double_player = TienLenPlayer(1)
        double_player.hand = [
            TienLenCard("S", "3"), TienLenCard("H", "3"),
            TienLenCard("S", "4"), TienLenCard("C", "4"),
            TienLenCard("D", "5"), TienLenCard("H", "5"),
        ]
        double = resolve_action(double_player.hand, "DOUBLE:3-3")
        self.assertEqual(len(double), 6)
        self.assertEqual(classify_action("DOUBLE:3-3", double), "double")

    def test_consecutive_pairs_compare_strength(self):
        lower = [
            TienLenCard("S", "3"), TienLenCard("C", "3"),
            TienLenCard("S", "4"), TienLenCard("C", "4"),
            TienLenCard("S", "5"), TienLenCard("C", "5"),
        ]
        higher = [
            TienLenCard("D", "4"), TienLenCard("H", "4"),
            TienLenCard("D", "5"), TienLenCard("H", "5"),
            TienLenCard("D", "6"), TienLenCard("H", "6"),
        ]
        self.assertTrue(can_beat(lower, "double", higher, "double"))
        self.assertFalse(can_beat(higher, "double", lower, "double"))


class TienLenEnvironmentTest(unittest.TestCase):
    def test_fixed_action_space_is_registered_and_game_runs(self):
        from rlcard.envs.registration import register

        try:
            register("tienlen", "env.tienlen:TienLenEnv")
        except ValueError:
            pass
        env = rlcard.make("tienlen", config={"seed": 7})
        env.set_agents([])
        state, player_id = env.reset()
        self.assertEqual(env.num_players, 4)
        self.assertEqual(env.num_actions, len(ACTION_LIST))
        self.assertEqual(len(state["raw_obs"]["hand"]), 13)
        self.assertIn(player_id, range(4))
        self.assertIn("3S", state["raw_obs"]["hand"])
        self.assertTrue(state["legal_actions"])

    def test_game_starts_and_has_thirteen_cards(self):
        game = TienLenGame(num_players=4)
        game.np_random.seed(7)
        state, player_id = game.init_game()
        self.assertEqual(sum(game.round.get_state(player_id)["num_cards"]), 52)
        self.assertEqual(len(game.round.players[player_id].hand), 13)
        self.assertIn("3S", [str(card) for card in game.round.players[player_id].hand])

    def test_seeded_random_game_completes(self):
        from rlcard.agents import RandomAgent

        from rlcard.envs.registration import register

        try:
            register("tienlen", "env.tienlen:TienLenEnv")
        except ValueError:
            pass
        env = rlcard.make("tienlen", config={"seed": 42})
        env.set_agents([RandomAgent(env.num_actions) for _ in range(4)])
        _, payoffs = env.run(is_training=False)
        self.assertTrue(env.is_over())
        self.assertAlmostEqual(payoffs.sum(), 0.0)
        self.assertEqual((payoffs > 0).sum(), 1)


if __name__ == "__main__":
    unittest.main()
