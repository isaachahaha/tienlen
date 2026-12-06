import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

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
from env.agents.human_agent import TienLenHumanAgent
from env.agents.rule_based import TienLenRuleBasedAgent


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

    def test_seeded_rule_based_game_completes(self):
        from rlcard.envs.registration import register, registry

        if "tienlen" not in registry.env_specs:
            register("tienlen", "env.tienlen:TienLenEnv")
        env = rlcard.make("tienlen", config={"seed": 19})
        env.set_agents(
            [
                TienLenRuleBasedAgent(env.num_actions)
                for _ in range(env.num_players)
            ]
        )
        _, payoffs = env.run(is_training=False)

        self.assertTrue(env.is_over())
        self.assertAlmostEqual(payoffs.sum(), 0.0)
        self.assertEqual((payoffs > 0).sum(), 1)


class TienLenRuleBasedAgentTest(unittest.TestCase):
    def setUp(self):
        self.agent = TienLenRuleBasedAgent(len(ACTION_LIST))

    def make_state(self, hand, legal_actions, num_cards, current_trick=None):
        action_ids = [ACTION_SPACE[action] for action in legal_actions]
        return {
            "legal_actions": {action_id: None for action_id in action_ids},
            "raw_legal_actions": legal_actions,
            "raw_obs": {
                "hand": hand,
                "played_cards": list(current_trick or []),
                "current_trick": list(current_trick or []),
                "num_cards": num_cards,
                "current_player": 0,
            },
        }

    def test_opening_prefers_a_legal_combination_containing_three_spades(self):
        state = self.make_state(
            ["3S", "3C", "4D"],
            ["3S", "PAIR:3:SC"],
            [3, 13, 13, 13],
        )

        self.assertEqual(
            self.agent.step(state),
            ACTION_SPACE["PAIR:3:SC"],
        )

    def test_responding_prefers_a_low_cost_play_over_passing(self):
        state = self.make_state(
            ["4S", "2H"],
            ["4S", "2H", "PASS"],
            [2, 8, 7, 9],
            current_trick=["3D"],
        )

        self.assertEqual(self.agent.step(state), ACTION_SPACE["4S"])

    def test_passes_a_costly_response_when_opponents_are_not_close_to_winning(self):
        state = self.make_state(
            ["2H", "3C"],
            ["2H", "PASS"],
            [2, 8, 7, 9],
            current_trick=["3D"],
        )

        self.assertEqual(self.agent.step(state), ACTION_SPACE["PASS"])

    def test_responds_to_an_opponent_near_going_out(self):
        state = self.make_state(
            ["2H", "3C"],
            ["2H", "PASS"],
            [2, 1, 7, 9],
            current_trick=["3D"],
        )

        self.assertEqual(self.agent.step(state), ACTION_SPACE["2H"])

    def test_eval_step_returns_probabilities_for_legal_action_text(self):
        state = self.make_state(
            ["4S", "2H"],
            ["4S", "2H", "PASS"],
            [2, 8, 7, 9],
            current_trick=["3D"],
        )

        action_id, info = self.agent.eval_step(state)

        self.assertEqual(action_id, ACTION_SPACE["4S"])
        self.assertEqual(info["probs"]["4S"], 1.0)
        self.assertEqual(sum(info["probs"].values()), 1.0)


class TienLenHumanAgentTest(unittest.TestCase):
    def setUp(self):
        self.agent = TienLenHumanAgent(len(ACTION_LIST))

    def make_state(self, legal_actions):
        action_ids = [ACTION_SPACE[action] for action in legal_actions]
        return {
            "legal_actions": {action_id: None for action_id in action_ids},
            "raw_legal_actions": legal_actions,
            "raw_obs": {
                "hand": ["3S", "4C"],
                "played_cards": [],
                "current_trick": [],
                "num_cards": [2, 13, 13, 13],
                "current_player": 0,
            },
            "action_record": [],
        }

    def test_prompts_again_for_invalid_input_and_returns_raw_action(self):
        state = self.make_state(["3S", "PAIR:3:SC"])
        state["raw_obs"]["opponent_hands"] = [["SECRET_CARD"]]
        state["action_record"] = [(2, "3S")]
        output = StringIO()
        with patch("builtins.input", side_effect=["not a number", "8", "1"]), \
                redirect_stdout(output):
            action = self.agent.step(state)

        self.assertTrue(self.agent.use_raw)
        self.assertEqual(action, "PAIR:3:SC")
        self.assertIn("Opening rule", output.getvalue())
        self.assertIn("┌─────────┐", output.getvalue())
        self.assertIn("Player 2: 3♠", output.getvalue())
        self.assertIn("0: 3♠", output.getvalue())
        self.assertIn("1: PAIR 3♠, 3♣", output.getvalue())
        self.assertIn("Enter a number", output.getvalue())
        self.assertIn("not in the legal-action list", output.getvalue())
        self.assertNotIn("SECRET_CARD", output.getvalue())

    def test_action_labels_convert_suits_without_changing_action_values(self):
        self.assertEqual(self.agent._format_action("3S"), "3♠")
        self.assertEqual(
            self.agent._format_action("PAIR:3:SC"),
            "PAIR 3♠, 3♣",
        )
        self.assertEqual(
            self.agent._format_action("TRIPLE:T:SCD"),
            "TRIPLE 10♠, 10♣, 10♦",
        )
        self.assertEqual(self.agent._format_action("BOMB:T"), "BOMB 10")
        self.assertEqual(self.agent._format_action("STRAIGHT:T-3"), "STRAIGHT 10-3")
        self.assertEqual(self.agent._format_action("PASS"), "PASS")

    def test_eval_step_returns_action_and_empty_info(self):
        state = self.make_state(["3S", "PAIR:3:SC"])
        with patch("builtins.input", return_value="0"), \
                redirect_stdout(StringIO()):
            action, info = self.agent.eval_step(state)

        self.assertEqual(action, "3S")
        self.assertEqual(info, {})

    def test_display_sorts_hand_ascending_and_renders_trick_as_cards(self):
        state = self.make_state(["3S", "PASS"])
        raw_obs = state["raw_obs"]
        raw_obs["hand"] = ["2H", "TD", "3C", "3S"]
        raw_obs["played_cards"] = ["3S", "4H"]
        raw_obs["current_trick"] = ["3S", "4H"]

        with patch("env.agents.human_agent.print_card") as render_cards, \
                redirect_stdout(StringIO()):
            self.agent._print_state(raw_obs, [], state["raw_legal_actions"])

        rendered_hand = render_cards.call_args_list[0].args[0]
        rendered_trick = render_cards.call_args_list[1].args[0]
        self.assertEqual(
            [str(card) for card in rendered_hand],
            ["3S", "3C", "TD", "2H"],
        )
        self.assertEqual(
            [str(card) for card in rendered_trick],
            ["3S", "4H"],
        )

    def test_returned_raw_action_is_accepted_by_environment(self):
        from rlcard.envs.registration import register, registry

        if "tienlen" not in registry.env_specs:
            register("tienlen", "env.tienlen:TienLenEnv")
        env = rlcard.make("tienlen", config={"seed": 23})
        state, _ = env.reset()
        state["raw_obs"]["current_player"] = env.get_player_id()
        self.assertTrue(state["raw_legal_actions"])

        with patch("builtins.input", return_value="0"), \
                redirect_stdout(StringIO()):
            action = self.agent.step(state)
        next_state, _ = env.step(action, raw_action=self.agent.use_raw)

        self.assertIn(action, state["raw_legal_actions"])
        self.assertNotEqual(next_state["raw_obs"]["hand"], state["raw_obs"]["hand"])


if __name__ == "__main__":
    unittest.main()
