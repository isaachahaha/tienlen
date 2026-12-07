"""RLCard DQN agent wrapper for the project's trained Tien Len checkpoint."""

from functools import lru_cache
from pathlib import Path

import torch
from rlcard.agents.dqn_agent import DQNAgent


DEFAULT_CHECKPOINT = Path(__file__).with_name("dqn.pth")


@lru_cache(maxsize=1)
def _load_checkpoint(checkpoint_path):
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(
            "Tien Len DQN checkpoint was not found: {}".format(path)
        )

    try:
        # dqn.py saves a full RLCard agent object, not just tensor weights.
        agent = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as error:
        raise RuntimeError(
            "Could not load the Tien Len DQN checkpoint at {}".format(path)
        ) from error

    if not isinstance(agent, DQNAgent):
        raise TypeError(
            "Expected an RLCard DQNAgent checkpoint at {}, got {}".format(
                path, type(agent).__name__
            )
        )

    agent.set_device(torch.device("cpu"))
    agent.q_estimator.qnet.eval()
    return agent


class TienLenDQNAgent:
    def __init__(self, num_actions, state_shape, checkpoint_path=None):
        self.num_actions = num_actions
        self.use_raw = False
        path = Path(checkpoint_path or DEFAULT_CHECKPOINT).resolve()
        self._agent = _load_checkpoint(str(path))

        if self._agent.num_actions != num_actions:
            raise ValueError(
                "DQN checkpoint has {} actions; this environment requires {}"
                .format(self._agent.num_actions, num_actions)
            )
        checkpoint_shape = list(self._agent.q_estimator.state_shape)
        if checkpoint_shape != list(state_shape):
            raise ValueError(
                "DQN checkpoint state shape {} does not match environment "
                "state shape {}".format(checkpoint_shape, list(state_shape))
            )

    def step(self, state):
        action, _ = self._agent.eval_step(state)
        return action

    def eval_step(self, state):
        return self._agent.eval_step(state)
