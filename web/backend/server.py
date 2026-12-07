"""Local HTTP server for playing Tien Len in a browser."""

import argparse
import json
import mimetypes
import os
import re
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

import rlcard
from rlcard.agents import RandomAgent
from rlcard.envs.registration import register, registry

if "tienlen" not in registry.env_specs:
    register("tienlen", "env.tienlen:TienLenEnv")


HUMAN_PLAYER = 0
BOT_TURN_DELAY_SECONDS = 2.0
WEB_ROOT = Path(__file__).resolve().parents[1]
FRONTEND_ROOT = WEB_ROOT / "frontend"
CARD_ROOT = WEB_ROOT / "cards"


class GameSession:
    def __init__(self, opponent, seed=None):
        if opponent not in ("random", "rule_based", "dqn"):
            raise ValueError("Unknown opponent {!r}".format(opponent))

        self.id = uuid.uuid4().hex
        self.opponent = opponent
        self.lock = threading.RLock()
        self.env = rlcard.make("tienlen", config={"seed": seed})

        if opponent == "rule_based":
            from env.agents.rule_based import TienLenRuleBasedAgent

            bot_agents = [
                TienLenRuleBasedAgent(self.env.num_actions)
                for _ in range(self.env.num_players - 1)
            ]
        elif opponent == "dqn":
            from env.agents.dqn_agent import TienLenDQNAgent

            bot_agents = [
                TienLenDQNAgent(
                    self.env.num_actions,
                    self.env.state_shape[0],
                )
                for _ in range(self.env.num_players - 1)
            ]
        else:
            bot_agents = [
                RandomAgent(self.env.num_actions)
                for _ in range(self.env.num_players - 1)
            ]

        self.agents = [None] + bot_agents
        self.env.set_agents(self.agents)
        self.env.reset()
        self.next_bot_action_at = None
        self._schedule_bot_action()

    def play(self, action):
        with self.lock:
            if self.env.is_over():
                raise ValueError("This game is already over")
            if self.env.get_player_id() != HUMAN_PLAYER:
                raise ValueError("It is not the human player's turn")
            if not isinstance(action, str):
                raise ValueError("Action must be a string")
            if action not in self.env.game.get_legal_actions():
                raise ValueError("That action is not currently legal")

            self.env.step(action, raw_action=True)
            self._schedule_bot_action()
            return self.snapshot()

    def advance(self):
        with self.lock:
            if (
                not self.env.is_over()
                and self.env.get_player_id() != HUMAN_PLAYER
                and self.next_bot_action_at is not None
                and time.monotonic() >= self.next_bot_action_at
            ):
                player_id = self.env.get_player_id()
                state = self.env.get_state(player_id)
                agent = self.agents[player_id]
                action, _ = agent.eval_step(state)
                self.env.step(action, raw_action=agent.use_raw)
                self._schedule_bot_action()
            return self.snapshot()

    def snapshot(self):
        with self.lock:
            state = self.env.get_state(HUMAN_PLAYER)
            raw_obs = state["raw_obs"]
            active = not self.env.is_over()
            current_player = self.env.get_player_id()
            winner = None
            payoffs = None
            if not active:
                winners = self.env.game.round.winner or []
                winner = winners[0] if winners else None
                payoffs = self.env.get_payoffs().tolist()

            return {
                "game_id": self.id,
                "status": "active" if active else "finished",
                "opponent": self.opponent,
                "human_player": HUMAN_PLAYER,
                "current_player": current_player,
                "last_player": self.env.game.round.last_player,
                "your_turn": active and current_player == HUMAN_PLAYER,
                "next_agent_action_in": (
                    max(0.0, self.next_bot_action_at - time.monotonic())
                    if active and self.next_bot_action_at is not None
                    else None
                ),
                "hand": raw_obs["hand"],
                "current_trick": raw_obs["current_trick"],
                "played_cards": raw_obs["played_cards"],
                "num_cards": raw_obs["num_cards"],
                "legal_actions": (
                    state["raw_legal_actions"]
                    if active and current_player == HUMAN_PLAYER
                    else []
                ),
                "history": [
                    {"player": player_id, "action": action}
                    for player_id, action in self.env.action_recorder[-32:]
                ],
                "must_include_three_spades": (
                    active
                    and current_player == HUMAN_PLAYER
                    and self.env.game.round.must_include_three_spades
                ),
                "winner": winner,
                "payoffs": payoffs,
            }

    def _schedule_bot_action(self):
        if (
            not self.env.is_over()
            and self.env.get_player_id() != HUMAN_PLAYER
        ):
            self.next_bot_action_at = (
                time.monotonic() + BOT_TURN_DELAY_SECONDS
            )
        else:
            self.next_bot_action_at = None


class GameStore:
    def __init__(self):
        self._games = {}
        self._lock = threading.Lock()

    def create(self, opponent, seed=None):
        game = GameSession(opponent, seed=seed)
        with self._lock:
            self._games[game.id] = game
        return game

    def get(self, game_id):
        with self._lock:
            game = self._games.get(game_id)
        if game is None:
            raise KeyError("Game not found")
        return game


class TienLenHTTPServer(ThreadingHTTPServer):
    def __init__(self, server_address, request_handler):
        super().__init__(server_address, request_handler)
        self.games = GameStore()
        self.daemon_threads = True


class TienLenRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/api/agents":
            self._send_json(
                200,
                [
                    {"id": "random", "name": "Random"},
                    {"id": "rule_based", "name": "Rule-based"},
                    {"id": "dqn", "name": "Trained DQN"},
                ],
            )
            return

        game_match = re.fullmatch(r"/api/games/([a-f0-9]+)", parsed.path)
        if game_match:
            try:
                snapshot = self.server.games.get(game_match.group(1)).snapshot()
            except KeyError as error:
                self._send_json(404, {"error": str(error)})
                return
            self._send_json(200, snapshot)
            return

        self._serve_static(parsed.path)

    def do_POST(self):
        parsed = urlparse(self.path)
        try:
            payload = self._read_json()
        except ValueError as error:
            self._send_json(400, {"error": str(error)})
            return

        if parsed.path == "/api/games":
            opponent = payload.get("opponent", "random")
            seed = payload.get("seed")
            if seed is not None and (
                not isinstance(seed, int) or isinstance(seed, bool)
            ):
                self._send_json(400, {"error": "Seed must be an integer"})
                return
            try:
                game = self.server.games.create(opponent, seed=seed)
            except ValueError as error:
                self._send_json(400, {"error": str(error)})
                return
            except (FileNotFoundError, RuntimeError, TypeError) as error:
                self._send_json(503, {"error": str(error)})
                return
            self._send_json(201, game.snapshot())
            return

        action_match = re.fullmatch(
            r"/api/games/([a-f0-9]+)/actions", parsed.path
        )
        if action_match:
            try:
                game = self.server.games.get(action_match.group(1))
            except KeyError as error:
                self._send_json(404, {"error": str(error)})
                return
            try:
                snapshot = game.play(payload.get("action"))
            except ValueError as error:
                self._send_json(400, {"error": str(error)})
                return
            self._send_json(200, snapshot)
            return

        advance_match = re.fullmatch(
            r"/api/games/([a-f0-9]+)/advance", parsed.path
        )
        if advance_match:
            try:
                game = self.server.games.get(advance_match.group(1))
            except KeyError as error:
                self._send_json(404, {"error": str(error)})
                return
            self._send_json(200, game.advance())
            return

        self._send_json(404, {"error": "Endpoint not found"})

    def _read_json(self):
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError as error:
            raise ValueError("Invalid Content-Length") from error
        if length < 1 or length > 65536:
            raise ValueError("Request body must be between 1 and 65536 bytes")
        try:
            payload = json.loads(self.rfile.read(length))
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            raise ValueError("Request body must be valid JSON") from error
        if not isinstance(payload, dict):
            raise ValueError("Request body must be a JSON object")
        return payload

    def _serve_static(self, request_path):
        if request_path.startswith("/cards/"):
            root = CARD_ROOT
            relative_path = request_path[len("/cards/"):]
        else:
            root = FRONTEND_ROOT
            relative_path = "index.html" if request_path == "/" else request_path.lstrip("/")

        try:
            candidate = (root / unquote(relative_path)).resolve()
            if os.path.commonpath((str(root.resolve()), str(candidate))) != str(
                root.resolve()
            ):
                raise ValueError("Path is outside the static directory")
            if not candidate.is_file():
                raise FileNotFoundError
            content = candidate.read_bytes()
        except (OSError, ValueError):
            self._send_json(404, {"error": "File not found"})
            return

        content_type = mimetypes.guess_type(str(candidate))[0]
        if content_type is None:
            content_type = "application/octet-stream"
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(content)

    def _send_json(self, status, value):
        content = json.dumps(value, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(content)


def main():
    parser = argparse.ArgumentParser(
        description="Run the Tien Len browser game on localhost."
    )
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")

    server = TienLenHTTPServer(("127.0.0.1", args.port), TienLenRequestHandler)
    print("Tien Len is available at http://127.0.0.1:{}".format(args.port))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping Tien Len server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
