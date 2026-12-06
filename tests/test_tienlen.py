import unittest

import numpy as np
import rlcard

from env.tienlen import (
    ACTION_LIST,
    ACTION_SPACE,
    TienLenCard,
    TienLenGame,
    TienLenPlayer,
    TienLenRound,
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
        pair = resolve_action(player.hand, "PAIR:5:SC")
        triple = resolve_action(player.hand, "TRIPLE:5:SCD")
        bomb = resolve_action(player.hand, "BOMB:5")
        self.assertEqual(len(pair), 2)
        self.assertEqual([str(card) for card in pair], ["5S", "5C"])
        self.assertEqual(classify_action("PAIR:5:SC", pair), "pair")
        self.assertEqual(len(triple), 3)
        self.assertEqual([str(card) for card in triple], ["5S", "5C", "5D"])
        self.assertEqual(classify_action("TRIPLE:5:SCD", triple), "triple")
        self.assertEqual(len(bomb), 4)
        self.assertEqual(classify_action("BOMB:5", bomb), "bomb")

    def test_initial_legal_actions_include_exact_card_subsets(self):
        players = [TienLenPlayer(player_id) for player_id in range(4)]
        players[0].hand = [
            TienLenCard(suit, "3") for suit in ("S", "C", "D", "H")
        ]
        round_state = TienLenRound(None, players, np.random.RandomState(0))

        legal = round_state.get_legal_actions()
        self.assertIn("PAIR:3:SC", legal)
        self.assertIn("PAIR:3:SH", legal)
        self.assertIn("TRIPLE:3:SCD", legal)
        self.assertEqual(
            [str(card) for card in resolve_action(players[0].hand, "PAIR:3:SC")],
            ["3S", "3C"],
        )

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

    def test_illegal_actions_are_rejected_without_state_change(self):
        players = [TienLenPlayer(player_id) for player_id in range(4)]
        players[0].hand = [TienLenCard("S", "3")]
        round_state = TienLenRound(None, players, np.random.RandomState(0))

        with self.assertRaisesRegex(ValueError, "Illegal Tien Len action"):
            round_state.proceed_round("PASS")
        self.assertEqual(round_state.current_player, 0)
        self.assertEqual([str(card) for card in players[0].hand], ["3S"])

        round_state.must_include_three_spades = False
        round_state.last_cards = [TienLenCard("H", "2")]
        round_state.last_kind = "single"
        round_state.last_player = 3
        with self.assertRaisesRegex(ValueError, "Illegal Tien Len action"):
            round_state.proceed_round("3S")
        self.assertEqual(round_state.current_player, 0)
        self.assertEqual([str(card) for card in players[0].hand], ["3S"])


class TienLenEnvironmentTest(unittest.TestCase):
    def test_fixed_action_space_is_registered_and_game_runs(self):
        from rlcard.envs.registration import register

        try:
            register("tienlen", "env.tienlen:TienLenEnv")
        except ValueError:
            pass
        env = rlcard.make(
            "tienlen", config={"seed": 7, "allow_step_back": True}
        )
        env.set_agents([])
        state, player_id = env.reset()
        self.assertEqual(env.num_players, 4)
        self.assertEqual(env.num_actions, len(ACTION_LIST))
        self.assertEqual(len(state["raw_obs"]["hand"]), 13)
        self.assertIn(player_id, range(4))
        self.assertIn("3S", state["raw_obs"]["hand"])
        self.assertTrue(state["legal_actions"])
        self.assertEqual(state["obs"].shape, (7, 52))
        original_timestep = env.timestep
        original_player = env.get_player_id()
        with self.assertRaisesRegex(ValueError, "Illegal Tien Len action"):
            env.step(ACTION_SPACE["PASS"])
        with self.assertRaisesRegex(ValueError, "Illegal Tien Len action"):
            env.step("PASS", raw_action=True)
        self.assertEqual(env.timestep, original_timestep)
        self.assertEqual(env.get_player_id(), original_player)
        self.assertEqual(env.action_recorder, [])

        three_spades_index = next(
            index for index, card in enumerate(init_deck()) if str(card) == "3S"
        )
        state, _ = env.step(ACTION_SPACE["3S"])
        self.assertEqual(state["obs"][1, three_spades_index], 1)
        self.assertEqual(state["obs"][2, three_spades_index], 1)
        restored_state, restored_player = env.step_back()
        self.assertEqual(restored_player, original_player)
        self.assertIn("3S", restored_state["raw_obs"]["hand"])
        self.assertEqual(env.action_recorder, [])
        self.assertEqual(env.timestep, original_timestep)

    def test_game_starts_and_has_thirteen_cards(self):
        game = TienLenGame(num_players=4)
        game.np_random.seed(7)
        state, player_id = game.init_game()
        self.assertEqual(sum(game.round.get_state(player_id)["num_cards"]), 52)
        self.assertEqual(len(game.round.players[player_id].hand), 13)
        self.assertIn("3S", [str(card) for card in game.round.players[player_id].hand])

    def test_step_back_restores_game_and_reset_clears_history(self):
        game = TienLenGame(allow_step_back=True)
        game.np_random.seed(7)
        game.init_game()
        original_player = game.get_player_id()
        original_hand = [str(card) for card in game.players[original_player].hand]

        game.step(game.get_legal_actions()[0])
        self.assertTrue(game.step_back())
        self.assertEqual(game.get_player_id(), original_player)
        self.assertEqual(
            [str(card) for card in game.players[original_player].hand],
            original_hand,
        )
        self.assertFalse(game.step_back())

        game.step(game.get_legal_actions()[0])
        game.init_game()
        self.assertFalse(game.step_back())

    def test_played_cards_remain_visible_after_trick_resets(self):
        game = TienLenGame()
        game.np_random.seed(17)
        game.init_game()
        game.step("3S")
        for _ in range(3):
            game.step("PASS")

        state = game.get_state(game.get_player_id())
        self.assertEqual(state["played_cards"], ["3S"])
        self.assertEqual(state["current_trick"], [])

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
