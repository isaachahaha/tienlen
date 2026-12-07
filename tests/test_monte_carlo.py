import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import rlcard
from rlcard.agents import RandomAgent
from rlcard.envs.registration import register, registry

from monte_carlo import load_agent, main


if "tienlen" not in registry.env_specs:
    register("tienlen", "env.tienlen:TienLenEnv")


class MonteCarloAgentTests(unittest.TestCase):
    def test_training_saves_a_loadable_rlcard_policy(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "policy.pth"
            with contextlib.redirect_stdout(io.StringIO()):
                main([
                    "--seed", "31",
                    "--episodes", "1",
                    "--evaluate-every", "1",
                    "--evaluation-games", "1",
                    "--hidden-size", "16",
                    "--output", str(checkpoint),
                ])

            env = rlcard.make("tienlen", config={"seed": 32})
            agent = load_agent(
                checkpoint,
                num_actions=env.num_actions,
                state_shape=env.state_shape[0],
            )
            env.set_agents(
                [agent] + [
                    RandomAgent(num_actions=env.num_actions)
                    for _ in range(env.num_players - 1)
                ]
            )
            _, payoffs = env.run(is_training=False)
            self.assertTrue(env.is_over())
            self.assertAlmostEqual(float(payoffs.sum()), 0.0)

    def test_loader_rejects_an_incompatible_action_space(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "policy.pth"
            with contextlib.redirect_stdout(io.StringIO()):
                main([
                    "--seed", "33",
                    "--episodes", "1",
                    "--evaluate-every", "1",
                    "--evaluation-games", "1",
                    "--hidden-size", "8",
                    "--output", str(checkpoint),
                ])

            env = rlcard.make("tienlen", config={"seed": 34})
            with self.assertRaisesRegex(ValueError, "actions"):
                load_agent(
                    checkpoint,
                    num_actions=env.num_actions + 1,
                    state_shape=env.state_shape[0],
                )


if __name__ == "__main__":
    unittest.main()
