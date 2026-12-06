# Tien Len (Thirteen) RLCard Environment

This project adds a four-player Tien Len environment to RLCard. It provides card dealing, turn management, legal-action generation, state encoding, payoff calculation, and project-local RLCard registration.

## Game Rules

### Players and Cards

- Four players play against each other.
- The standard 52-card deck is shuffled.
- Each player receives 13 cards.
- The player holding the 3 of spades starts the initial trick.

### Rank and Suit Order

Ranks are ordered from lowest to highest:

`3, 4, 5, 6, 7, 8, 9, T, J, Q, K, A, 2`

Therefore, 3 is the lowest rank and 2 is the highest rank.

Suits are ordered from lowest to highest:

`Spades, Clubs, Diamonds, Hearts`

The 3 of spades is therefore the lowest card in the game.

### Valid Combinations

The environment supports:

- **Single:** one card
- **Pair:** two cards of the same rank
- **Triple:** three cards of the same rank
- **Straight:** at least three consecutive ranks
- **Consecutive pairs:** at least three consecutive pairs
- **Bomb:** four cards of the same rank
- **Pass:** passes the current trick

In a trick, a played combination must use the same category and contain the same number of cards as the previous combination, except that a bomb can beat a non-bomb combination.

Straights and consecutive pairs cannot wrap around: the 2 cannot be used in a sequence with aces or 3s.

### Turn Flow

1. The game deals 13 cards to every player.
2. The player with 3S starts.
3. The starting player must include 3S in their first play.
4. A player may play a legal combination that beats the previous combination.
5. If a player cannot or chooses not to beat the combination, they may pass.
6. When all but the controlling player pass, the trick resets.
7. The controlling player starts the next trick and may play any valid combination.
8. The first player to empty their hand wins.

## Implementation Structure

The implementation is project-local and is contained in [env/tienlen.py](tienlen.py).

### Card and Rule Components

- `TienLenCard`
  - Extends RLCard's `Card`.
  - Stores rank and suit.
  - Provides rank and suit strength values.

- `TienLenPlayer`
  - Stores a player ID and hand.

- `TienLenDealer`
  - Creates and shuffles all 52 cards.
  - Deals 13 cards to each player.

- `TienLenJudger`
  - Finds the winning player.
  - Assigns one positive payoff to the winner and negative payoffs to the other players.

### Game Components

- `TienLenRound`
  - Tracks the active player.
  - Tracks the controlling player and previous combination.
  - Counts passes.
  - Generates legal actions.
  - Applies played actions to the hand.

- `TienLenGame`
  - Implements the RLCard game interface.
  - Initializes the deck and players.
  - Advances the game through `step`.
  - Returns terminal status and player states.
  - Supports optional state snapshots for `step_back`; resetting a game
    clears those snapshots.

- `TienLenEnv`
  - Inherits RLCard's `Env`.
  - Converts integer actions to action text.
  - Converts raw game states into RL observations.
  - Provides legal-action IDs.
  - Calculates payoffs.

## Action Representation

The environment exposes a fixed action space. Each action has a stable integer ID.

Examples:

- `"PASS"`
- `"3S"` for a single
- `"PAIR:5:SC"` for the 5 of spades and 5 of clubs
- `"TRIPLE:K:SCD"` for the king of spades, clubs, and diamonds
- `"BOMB:2"` for four 2s
- `"STRAIGHT:3-5"` for a 3-4-5 straight
- `"DOUBLE:3-3"` for 3-3-4-4-5-5 consecutive pairs

Pair and triple actions specify the exact suits, allowing the agent to choose
which cards of a rank to spend. Bombs use all four suits of a rank. Straights
and consecutive-pair actions still choose the highest-suit available cards for
each rank to keep the fixed action space manageable and compatible with DQN.

Some abstract actions may be unavailable depending on the hand and trick. RLCard receives only the IDs that correspond to currently legal actions.
Attempts to pass or play an action that is not legal in the current state raise
`ValueError` without advancing the game.

## State Observation

The `obs` array has shape `[7, 52]`:

1. Current player's hand
2. All cards played so far
3. Cards in the current trick
4. Player 0's card count
5. Player 1's card count
6. Player 2's card count
7. Player 3's card count

The first three planes use one value per card. The remaining planes store a
card count in column zero. Because the observation shape and action IDs have
changed, DQN models trained with earlier versions of this environment must be
trained again.

Each state dictionary also contains:

- `obs`: encoded NumPy observation
- `legal_actions`: ordered mapping of legal action IDs
- `raw_obs`: original game-state dictionary
- `raw_legal_actions`: action text for each legal ID
- `action_record`: actions taken in the current game

## Payoffs

The winner receives `1.0`.

Each other player receives `-1/3`, for a payoff sum of zero:

```text
[1.0, -0.333333, -0.333333, -0.333333]
```

The winner's position is permuted according to which player wins.

## Registration

[main.py](../main.py) registers the environment before creating it:

```python
from rlcard.envs.registration import register

register(
    env_id="tienlen",
    entry_point="env.tienlen:TienLenEnv",
)
```

The environment can then be created through:

```python
import rlcard

env = rlcard.make("tienlen", config={"seed": 42})
```

The `tienlen` choice is also available in the project CLI.

## Running the Example

From the project root:

```powershell
.\\.venv\\Scripts\\python.exe main.py --env tienlen
```

The example uses four `RandomAgent` instances, runs one complete game, and prints:

- Generated trajectories
- A raw observation
- Raw legal actions
- Final payoffs

## Testing

Run the focused test suite:

```powershell
.\\.venv\\Scripts\\python.exe -m unittest tests.test_tienlen -v
```

The tests cover:

- Rank and suit ordering
- Pair, triple, and bomb resolution
- Straight and consecutive-pair resolution
- Initial 13-card deals
- 3 of spades start behavior
- Environment registration
- Fixed action-space size
- Full seeded random games
- Terminal payoff totals