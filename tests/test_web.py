import json
import threading
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from web.backend.server import (
    BOT_TURN_DELAY_SECONDS,
    GameSession,
    TienLenHTTPServer,
    TienLenRequestHandler,
)


class TienLenWebServerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = TienLenHTTPServer(
            ("127.0.0.1", 0), TienLenRequestHandler
        )
        cls.thread = threading.Thread(
            target=cls.server.serve_forever,
            daemon=True,
        )
        cls.thread.start()
        cls.base_url = "http://127.0.0.1:{}".format(
            cls.server.server_address[1]
        )

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.thread.join()
        cls.server.server_close()

    def request_json(self, path, payload=None):
        data = None
        headers = {}
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        request = Request(self.base_url + path, data=data, headers=headers)
        with urlopen(request) as response:
            return response.status, response.headers, response.read()

    def test_serves_frontend_and_card_art(self):
        status, headers, body = self.request_json("/")
        self.assertEqual(status, 200)
        self.assertIn("text/html", headers["Content-Type"])
        self.assertIn(b"<title>Tien Len</title>", body)
        self.assertIn(b'<option value="dqn">Trained DQN</option>', body)

        status, headers, body = self.request_json(
            "/cards/English_pattern_3_of_spades.svg"
        )
        self.assertEqual(status, 200)
        self.assertIn("image/svg+xml", headers["Content-Type"])
        self.assertIn(b"<svg", body)

    def test_lists_bots_and_creates_game_without_exposing_other_hands(self):
        status, _, body = self.request_json("/api/agents")
        self.assertEqual(status, 200)
        self.assertEqual(
            [agent["id"] for agent in json.loads(body)],
            ["random", "rule_based", "dqn"],
        )

        status, _, body = self.request_json(
            "/api/games",
            {"opponent": "rule_based", "seed": 1},
        )
        self.assertEqual(status, 201)
        game = json.loads(body)
        self.assertEqual(game["status"], "active")
        self.assertTrue(game["hand"])
        self.assertNotIn("hands", game)

    def test_accepts_legal_human_action_and_rejects_illegal_action(self):
        _, _, body = self.request_json(
            "/api/games",
            {"opponent": "rule_based", "seed": 5},
        )
        game = json.loads(body)
        path = "/api/games/{}/actions".format(game["game_id"])

        request = Request(
            self.base_url + path,
            data=json.dumps({"action": "not a legal action"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with self.assertRaises(HTTPError) as error:
            urlopen(request)
        self.assertEqual(error.exception.code, 400)
        error_body = json.loads(error.exception.read())
        self.assertIn("not currently legal", error_body["error"])

        status, _, body = self.request_json(
            path,
            {"action": game["legal_actions"][0]},
        )
        self.assertEqual(status, 200)
        updated = json.loads(body)
        self.assertIn(updated["status"], ("active", "finished"))
        self.assertNotIn("hands", updated)

    def test_bot_plays_at_most_once_after_each_two_second_delay(self):
        with patch("web.backend.server.time.monotonic", return_value=100.0):
            game = GameSession("rule_based", seed=0)
            self.assertEqual(
                game.snapshot()["next_agent_action_in"],
                BOT_TURN_DELAY_SECONDS,
            )

        self.assertEqual(game.env.get_player_id(), 1)
        self.assertEqual(game.next_bot_action_at, 100.0 + BOT_TURN_DELAY_SECONDS)
        self.assertEqual(game.env.action_recorder, [])

        with patch("web.backend.server.time.monotonic", return_value=101.9):
            waiting = game.advance()
        self.assertEqual(game.env.action_recorder, [])
        self.assertAlmostEqual(waiting["next_agent_action_in"], 0.1)

        with patch("web.backend.server.time.monotonic", return_value=102.0):
            next_turn = game.advance()
        self.assertEqual(len(game.env.action_recorder), 1)
        self.assertEqual(game.env.get_player_id(), 2)
        self.assertEqual(
            game.next_bot_action_at,
            102.0 + BOT_TURN_DELAY_SECONDS,
        )
        self.assertEqual(
            next_turn["next_agent_action_in"],
            BOT_TURN_DELAY_SECONDS,
        )

        with patch("web.backend.server.time.monotonic", return_value=103.9):
            game.advance()
        self.assertEqual(len(game.env.action_recorder), 1)

    @unittest.skipUnless(
        Path("env/agents/dqn.pth").is_file(),
        "project DQN checkpoint is not present",
    )
    def test_trained_dqn_checkpoint_plays_a_legal_move(self):
        _, _, body = self.request_json(
            "/api/games",
            {"opponent": "dqn", "seed": 5},
        )
        snapshot = json.loads(body)
        self.assertEqual(snapshot["opponent"], "dqn")
        self.assertEqual(snapshot["current_player"], 0)

        action_path = "/api/games/{}/actions".format(snapshot["game_id"])
        _, _, body = self.request_json(
            action_path,
            {"action": snapshot["legal_actions"][0]},
        )
        self.assertEqual(json.loads(body)["current_player"], 1)

        game = self.server.games.get(snapshot["game_id"])
        with patch(
            "web.backend.server.time.monotonic",
            return_value=game.next_bot_action_at,
        ):
            _, _, body = self.request_json(
                "/api/games/{}/advance".format(snapshot["game_id"]),
                {},
            )

        updated = json.loads(body)
        self.assertEqual(len(updated["history"]), 2)
        self.assertEqual(updated["history"][-1]["player"], 1)


if __name__ == "__main__":
    unittest.main()
