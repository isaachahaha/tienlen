import argparse
import os

import numpy as np
import rlcard
import torch
from rlcard.agents import RandomAgent
from rlcard.envs.registration import register, registry
from rlcard.utils import set_seed


if "tienlen" not in registry.env_specs:
    register(
        env_id="tienlen",
        entry_point="env.tienlen:TienLenEnv",
    )


def evaluate(args):
    if not os.path.isfile(args.model):
        raise FileNotFoundError("Model file not found: {}".format(args.model))

    set_seed(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    env = rlcard.make("tienlen", config={"seed": args.seed})
    agent = torch.load(args.model, map_location=device, weights_only=False)

    if agent.num_actions != env.num_actions:
        raise ValueError(
            "Model has {} actions, but Tien Len requires {}. Check that this "
            "is a Tien Len model.".format(agent.num_actions, env.num_actions)
        )
    if list(agent.q_estimator.state_shape) != env.state_shape[0]:
        raise ValueError(
            "Model state shape {} does not match Tien Len state shape {}.".format(
                agent.q_estimator.state_shape, env.state_shape[0]
            )
        )

    agent.set_device(device)
    if args.opponent in ("rule-based", "mixed"):
        from env.agents.rule_based import TienLenRuleBasedAgent

        rule_based_count = 2 if args.opponent == "mixed" else env.num_players - 1
        opponents = [
            TienLenRuleBasedAgent(num_actions=env.num_actions)
            for _ in range(rule_based_count)
        ]
        if args.opponent == "mixed":
            opponents.append(RandomAgent(num_actions=env.num_actions))
    else:
        opponents = [
            RandomAgent(num_actions=env.num_actions)
            for _ in range(env.num_players - 1)
        ]
    env.set_agents(
        [agent] + opponents
    )

    payoffs = np.zeros(env.num_players, dtype=float)
    wins = 0
    for _ in range(args.games):
        _, game_payoffs = env.run(is_training=False)
        payoffs += game_payoffs
        wins += int(game_payoffs[0] > 0)

    print("Model: {}".format(args.model))
    print("Games: {}".format(args.games))
    print("Opponents: {}".format(args.opponent))
    print("Model wins: {} ({:.1%})".format(wins, wins / args.games))
    print("Average payoffs by seat: {}".format((payoffs / args.games).tolist()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate a saved Tien Len DQN against Tien Len bots."
    )
    parser.add_argument(
        "--model",
        default=os.path.join("experiments", "tienlen_dqn_result", "model.pth"),
        help="Path to the saved DQN model.",
    )
    parser.add_argument("--games", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--opponent",
        choices=("random", "rule-based", "mixed"),
        default="random",
        help=(
            "Opponent setup: all random, all rule-based, or two rule-based "
            "and one random (default: random)."
        ),
    )
    args = parser.parse_args()
    if args.games < 1:
        parser.error("--games must be at least 1")
    evaluate(args)
