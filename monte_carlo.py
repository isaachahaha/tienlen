"""Train a Monte Carlo REINFORCE policy for the project RLCard Tien Len env."""

import argparse
import json
import math
import os
from pathlib import Path

import rlcard
import torch
from rlcard.agents import RandomAgent
from rlcard.envs.registration import register, registry
from rlcard.utils import get_device, set_seed, tournament
from torch import nn
from torch.distributions import Categorical


CHECKPOINT_FORMAT = "tienlen_monte_carlo_policy"
CHECKPOINT_VERSION = 1


class PolicyNetwork(nn.Module):
    def __init__(self, state_shape, num_actions, hidden_size):
        super().__init__()
        input_size = math.prod(state_shape)
        self.layers = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, num_actions),
        )

    def forward(self, observation):
        return self.layers(observation.reshape(observation.shape[0], -1))


class MonteCarloAgent:
    """RLCard agent using a masked categorical policy and episodic REINFORCE."""

    use_raw = False

    def __init__(
        self,
        num_actions,
        state_shape,
        hidden_size=128,
        learning_rate=0.0003,
        entropy_coefficient=0.01,
        device=None,
    ):
        if type(num_actions) is not int or num_actions < 1:
            raise ValueError("num_actions must be a positive integer")
        if not state_shape or any(type(size) is not int or size < 1 for size in state_shape):
            raise ValueError("state_shape must contain positive integers")
        if type(hidden_size) is not int or hidden_size < 1:
            raise ValueError("hidden_size must be a positive integer")
        if not math.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be positive and finite")
        if not math.isfinite(entropy_coefficient) or entropy_coefficient < 0:
            raise ValueError("entropy_coefficient must be nonnegative and finite")

        self.num_actions = num_actions
        self.state_shape = tuple(state_shape)
        self.hidden_size = hidden_size
        self.learning_rate = learning_rate
        self.entropy_coefficient = entropy_coefficient
        self.device = device or get_device()
        self.policy = PolicyNetwork(self.state_shape, num_actions, hidden_size).to(self.device)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=learning_rate)
        self.baseline = 0.0
        self.log_probs = []
        self.entropies = []

    def _masked_logits(self, state):
        legal_actions = list(state["legal_actions"])
        if not legal_actions:
            raise ValueError("cannot select an action when no legal actions are available")

        observation = torch.as_tensor(
            state["obs"], dtype=torch.float32, device=self.device
        ).reshape(1, -1)
        logits = self.policy(observation).squeeze(0)
        legal_mask = torch.zeros(self.num_actions, dtype=torch.bool, device=self.device)
        legal_mask[legal_actions] = True
        return logits.masked_fill(~legal_mask, -torch.inf)

    def begin_episode(self):
        self.log_probs.clear()
        self.entropies.clear()

    def step(self, state):
        self.policy.train()
        distribution = Categorical(logits=self._masked_logits(state))
        action = distribution.sample()
        self.log_probs.append(distribution.log_prob(action))
        self.entropies.append(distribution.entropy())
        return action.item()

    @torch.no_grad()
    def eval_step(self, state):
        self.policy.eval()
        logits = self._masked_logits(state)
        action = logits.argmax().item()
        return action, {}

    def update_episode(self, reward):
        if not self.log_probs:
            raise RuntimeError("no training decisions were recorded for this episode")

        advantage = float(reward) - self.baseline
        loss = -advantage * torch.stack(self.log_probs).sum()
        loss -= self.entropy_coefficient * torch.stack(self.entropies).sum()

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 5.0)
        self.optimizer.step()

        loss_value = loss.item()
        self.baseline = 0.95 * self.baseline + 0.05 * float(reward)
        self.begin_episode()
        return loss_value


def save_checkpoint(path, agent, episode):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    checkpoint = {
        "format": CHECKPOINT_FORMAT,
        "version": CHECKPOINT_VERSION,
        "num_actions": agent.num_actions,
        "state_shape": list(agent.state_shape),
        "hidden_size": agent.hidden_size,
        "learning_rate": agent.learning_rate,
        "entropy_coefficient": agent.entropy_coefficient,
        "baseline": agent.baseline,
        "episode": episode,
        "policy_state_dict": {
            key: value.detach().cpu()
            for key, value in agent.policy.state_dict().items()
        },
    }
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def load_agent(path, num_actions, state_shape, device=None):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if (checkpoint.get("format") != CHECKPOINT_FORMAT
            or checkpoint.get("version") != CHECKPOINT_VERSION):
        raise ValueError("unsupported Monte Carlo policy checkpoint")
    if checkpoint.get("num_actions") != num_actions:
        raise ValueError(
            "checkpoint has {} actions; environment requires {}".format(
                checkpoint.get("num_actions"), num_actions
            )
        )
    if checkpoint.get("state_shape") != list(state_shape):
        raise ValueError(
            "checkpoint state shape {} does not match environment state shape {}"
            .format(checkpoint.get("state_shape"), list(state_shape))
        )

    agent = MonteCarloAgent(
        num_actions=num_actions,
        state_shape=state_shape,
        hidden_size=checkpoint["hidden_size"],
        learning_rate=checkpoint["learning_rate"],
        entropy_coefficient=checkpoint["entropy_coefficient"],
        device=device,
    )
    agent.policy.load_state_dict(checkpoint["policy_state_dict"])
    agent.baseline = checkpoint["baseline"]
    agent.policy.eval()
    return agent


def train(args):
    if "tienlen" not in registry.env_specs:
        register("tienlen", "env.tienlen:TienLenEnv")

    set_seed(args.seed)
    env = rlcard.make("tienlen", config={"seed": args.seed})
    agent = MonteCarloAgent(
        num_actions=env.num_actions,
        state_shape=env.state_shape[0],
        hidden_size=args.hidden_size,
        learning_rate=args.learning_rate,
        entropy_coefficient=args.entropy,
        device=get_device(),
    )
    env.set_agents(
        [agent] + [RandomAgent(num_actions=env.num_actions)
                   for _ in range(env.num_players - 1)]
    )

    for episode in range(1, args.episodes + 1):
        agent.begin_episode()
        _, payoffs = env.run(is_training=True)
        reward = float(payoffs[0])
        loss = agent.update_episode(reward)

        if episode % args.evaluate_every == 0 or episode == args.episodes:
            win_rate = tournament(env, args.evaluation_games)[0]
            save_checkpoint(args.output, agent, episode)
            print(json.dumps({
                "episode": episode,
                "reward": reward,
                "baseline": agent.baseline,
                "loss": loss,
                "evaluation_games": args.evaluation_games,
                "win_rate": win_rate,
                "checkpoint": str(args.output),
            }), flush=True)

    return agent


def positive_int(value):
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def positive_float(value):
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive and finite")
    return parsed


def nonnegative_float(value):
    parsed = float(value)
    if not math.isfinite(parsed) or parsed < 0:
        raise argparse.ArgumentTypeError("must be nonnegative and finite")
    return parsed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--episodes", type=positive_int, default=10000)
    parser.add_argument("--evaluate-every", type=positive_int, default=100)
    parser.add_argument("--evaluation-games", type=positive_int, default=100)
    parser.add_argument("--hidden-size", type=positive_int, default=128)
    parser.add_argument("--learning-rate", type=positive_float, default=0.0003)
    parser.add_argument("--entropy", type=nonnegative_float, default=0.01)
    parser.add_argument(
        "--output",
        default=os.path.join("experiments", "tienlen_monte_carlo", "model.pth"),
    )
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    train(args)


if __name__ == "__main__":
    main()