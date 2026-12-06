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

Evaluate that saved model against three random bots:

```powershell
python evaluate_model.py
```

By default this evaluates 1,000 games using
`experiments/tienlen_dqn_result/model.pth`. Use `--model <path>` to select a
different model and `--games <count>` to change the number of games.

## Test

Run the Tien Len unit and integration tests:

```powershell
python -m unittest tests.test_tienlen -v
```

## Project Layout

- [`main.py`](main.py): command-line runner and project-local environment
  registration.
- [`dqn.py`](dqn.py): DQN/NFSP training runner.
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
