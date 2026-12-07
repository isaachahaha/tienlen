# Tien Len RLCard Project

A project-local implementation of **Tien Len (Thirteen)** as an environment for
[RLCard](https://github.com/datamllab/rlcard). The repository also includes a
small command-line example that runs random agents in a selected RLCard
environment.

## Requirements

- Python
- The packages listed in [`requirements.txt`](requirements.txt)

## Setup

From the project root, create and activate a virtual environment, then install
the dependencies:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If PowerShell prevents environment activation, run the interpreter and pip
directly through `.venv\Scripts\python.exe`.

## Run a Game

Run a random-agent game of Tien Len:

```powershell
python main.py --env tienlen
```

The example seeds the environment and agents, runs a complete game, and prints
the trajectories, a sample observation, legal actions, and final payoffs. The
command-line program also supports RLCard's `blackjack`, `leduc-holdem`,
`limit-holdem`, `doudizhu`, `mahjong`, `no-limit-holdem`, `uno`, `gin-rummy`,
and `bridge` environments.

Run a Tien Len self-play game with the deterministic rule-based agent:

```powershell
python main.py --env tienlen --agent rule-based
```

The rule-based agent uses only the current hand, public card counts, trick
history, and environment-provided legal actions.

Play a human seat against random bots:

```powershell
python main.py --env tienlen --agent human
```

By default, the human plays seat 0. Choose another seat with `--human-seat 1`,
and use `--opponent-agent rule-based` or `--opponent-agent dqn` to select the
bots. The DQN option loads `env/agents/dqn.pth`.
The human prompt lists only currently legal actions; select one by its number.

## Play in a Browser

Start the local web server from the project root:

```powershell
python -m web.backend.server
```

Then open `http://127.0.0.1:8765`. Choose random or rule-based opponents and
select a legal play from the browser controls. The server binds to localhost
and keeps game state in memory for the lifetime of the process.
The trained DQN opponent loads `env/agents/dqn.pth` when selected. The
checkpoint is a serialized RLCard agent, so only use a checkpoint you trust.

## Train a DQN Agent

The DQN runner trains the first seat against three random agents. Tien Len is
the default environment:

```powershell
python dqn.py --env tienlen
```

For a quick smoke run, reduce the episode and evaluation counts:

```powershell
python dqn.py --env tienlen --num_episodes 10 --num_eval_games 10 --evaluate_every 5
```

The `rlcard[torch]` requirement installs the optional PyTorch dependencies used
by RLCard's DQN/NFSP agents and performance plotting. Results are saved under
`experiments/tienlen_dqn_result/` by default; `--log_dir` can override this.

## Train a Monte Carlo Policy

`monte_carlo.py` trains a REINFORCE policy with complete-game returns. The
learner samples among legal actions, plays against three random agents, and
updates its policy after each game using the final RLCard payoff. It uses a
moving reward baseline and entropy regularization; it does not use a value
network or replay buffer.

```powershell
python monte_carlo.py --episodes 10000 --output experiments/tienlen_monte_carlo/model.pth
```

The saved policy is an RLCard-compatible agent, but it is not a DQN checkpoint.
Load it with `load_agent` and provide it to an RLCard environment:

```python
import rlcard
from rlcard.agents import RandomAgent
from monte_carlo import load_agent

env = rlcard.make("tienlen", config={"seed": 42})
agent = load_agent("experiments/tienlen_monte_carlo/model.pth",
                   env.num_actions, env.state_shape[0])
env.set_agents([agent] + [RandomAgent(env.num_actions) for _ in range(3)])
```

## Train a DMC Agent

The RLCard DMC runner also supports Tien Len:

```powershell
python dmc.py --env tienlen
```

By default, DMC writes its model and logs to
`experiments/tienlen_dmc_result/`. Use `--cuda` to select visible GPUs, or omit
it to train on CPU.

Evaluate that saved model against three random bots:

```powershell
python evaluate_model.py
```

By default this evaluates 1,000 games using
`experiments/tienlen_dqn_result/model.pth`. Use `--model <path>` to select a
different model and `--games <count>` to change the number of games. To play
against the rule-based Tien Len agents instead:

```powershell
python evaluate_model.py --opponent rule-based
```

For a mixed matchup with two rule-based bots and one random bot:

```powershell
python evaluate_model.py --opponent mixed
```

## Test

Run the Tien Len unit and integration tests:

```powershell
python -m unittest tests.test_tienlen -v
```

## Project Layout

- [`main.py`](main.py): command-line runner and project-local environment
  registration.
- [`dqn.py`](dqn.py): DQN/NFSP training runner.
- [`monte_carlo.py`](monte_carlo.py): terminal-return REINFORCE trainer and
  RLCard-compatible policy loader.
- [`dmc.py`](dmc.py): DMC training runner.
- [`env/agents/rule_based.py`](env/agents/rule_based.py): deterministic Tien Len agent.
- [`env/agents/dqn_agent.py`](env/agents/dqn_agent.py): trained DQN agent adapter.
- [`env/agents/human_agent.py`](env/agents/human_agent.py): interactive Tien Len agent.
- [`web/frontend/`](web/frontend/): browser interface.
- [`web/backend/server.py`](web/backend/server.py): local game API and static-file server.
- [`web/cards/`](web/cards/): card face artwork used in the browser.
- [`env/tienlen.py`](env/tienlen.py): Tien Len cards, rules, game engine, and
  RLCard environment adapter.
- [`env/README.md`](env/README.md): detailed game rules, action/state formats,
  payoffs, and implementation notes.
- [`tests/test_tienlen.py`](tests/test_tienlen.py): focused rule and environment
  tests.

## Tien Len at a Glance

The environment uses a standard 52-card deck and four players with 13 cards
each. Ranks increase from 3 to 2; suits increase from spades, clubs, diamonds,
to hearts. The player holding 3S starts and must play a combination containing
it. Supported combinations are singles, pairs, triples, straights, consecutive
pairs, and four-of-a-kind bombs. The first player to empty their hand wins.

The environment exposes a fixed integer action space with only the current
legal action IDs enabled in each state. Payoffs are zero-sum: the winner
receives `1`, and each other player receives `-1/3`.
