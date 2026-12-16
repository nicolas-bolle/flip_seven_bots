# Write and test a bot

A bot subclasses `Bot` and implements `choose(view)`, returning one of
`view.legal_moves`. The view is the bot's own copy of everything public at the
table, but not the order of the deck. The
[reference](reference.md#writing-bots) describes decisions, moves, views, and
the lookahead tools in full.

## 1. Write the bot

Add a module such as `src/flip_seven_bots/bots/careful.py`:

```python
from flip_seven_bots.bots import Bot, kinds, policies
from flip_seven_bots.game import GameView, HitOrStay, Move


class CarefulBot(Bot):
    def __init__(self, *, threshold: int, random_state: int | None = None) -> None:
        if threshold < 0:
            raise ValueError('threshold must not be negative')
        self.threshold = threshold

    def choose(self, view: GameView) -> Move:
        decision = view.decision
        if isinstance(decision, HitOrStay):
            return policies.stay_at_threshold(view, decision, self.threshold)
        return policies.first_legal(view)


kinds.register('careful', CarefulBot)
```

`view.decision` says what is being decided: hit or stay, a target for an
action card, a card to swap, steal, or discard, or a Brutal Mode bonus. The
view's `seat` is the seat deciding. A good
structure is to match on it and hand each case to a function from
`bots.policies` (simple rules) or `bots.rollouts` (simulation); see
[Building a bot](reference.md#building-a-bot).

The rules for a bot that can be saved, loaded, or passed to a tournament:

- Every bot must play legal moves for any table size from
  `MIN_PLAYERS_PER_GAME` (2) through `MAX_PLAYERS_PER_GAME` (10) in every game
  mode. Bots that adapt to table size can inspect `player_count` in `on_game_start(seat, player_count, rules)` or
  `len(view.players)` in `choose(view)` (handling `choose` even if
  `on_game_start` was not called).
- Each `__init__` argument is a parameter and must be keyword-only (declared
  after `*`), so bots are always built as `CarefulBot(threshold=25)`. Annotate
  each one and store it as an attribute of the same name
  (`self.threshold = threshold`), so the bot can be copied for each game,
  saved, and shown in the same form. `*args` and `**kwargs` are not allowed.
- Every bot also accepts `random_state: int | None = None`, after its parameters, even
  if it ignores it. A bot that uses randomness builds its own
  `Random(random_state)` from it. The random state is not a parameter and is not
  saved.
- Validate in `__init__` and raise `ValueError`; a bot holding arrays checks
  their shapes there. Keep it cheap, since it runs once per bot per game.
- Treat parameter values as read-only: the copies made for each game share
  them.

Parameters may be `int`, `float`, `bool`, `str`, a `tuple[T, ...]` of one of
those, or `np.ndarray`. Registration rejects any other type.

## 2. Register it and save a bot file

Import the module at the end of `src/flip_seven_bots/bots/__init__.py` so
registration runs when the package loads:

```python
from . import careful as careful
```

Registration lets bot files name the kind `careful`. Save a configured bot to
the `bots/` folder in the working directory:

```python
from flip_seven_bots.bots import BotSpec
from flip_seven_bots.bots.careful import CarefulBot

spec = BotSpec.from_bot(CarefulBot(threshold=25), name='Careful 25')
spec.dump('bots/careful-25.toml')
spec = BotSpec.load('bots/careful-25.toml')
bot = spec(random_state=42)
```

The file name, `careful-25`, is now a bot name in every command and setup
screen; a path to any `.toml` file also works. The file is readable TOML:

```toml
kind = "careful"
name = "Careful 25"
commit = "1baff78"

[params]
threshold = 25
```

`name` is the required, non-blank display name and `commit` records the
code that saved it; edit either freely. Array parameters are saved to an
`.npz` file beside the TOML file, named by its `arrays` entry. A bot file is
only promised to work with the code that saved it; loading reports a clear
error if a parameter is missing, unknown, or of the wrong type or shape.

For in-memory serialization, `toml, npz = spec.dumps()` returns the TOML text
and, for array parameters, NPZ bytes; `BotSpec.loads(toml, npz)` reads them
back. `dump` and `load` do the same with files, and every way of saving or
loading checks the parameters, including by constructing the bot.

A name used both by a bundled preset (in `src/flip_seven_bots/bots/presets/`)
and by a file in `bots/` is an error. To bundle a bot, add its file to
`presets/` and its name to `PRESETS` in `bots/library.py`.

## 3. Try it

```shell
uv run flip7 bots
uv run flip7 compare careful-25 threshold-30 --games 100 --random-state 42 --jobs 2
uv run flip7 trace --bot careful-25 --bot random --random-state 1 --step
```

## 4. Test it

```shell
uv run pytest tests/test_bots.py
```

The conformance test there plays every preset in all three game modes, and
checks that its moves are legal and that games with a fixed random state repeat
exactly.
Add focused tests for your strategy's own decisions; build exact situations
with `Game(..., deck=Deck.stacked(cards))`.

## Experiment from Python

`run_tournament` accepts three kinds of bot:

- An instance of a bot following the rules above, used only as a prototype.
  `fresh` builds a copy with the same parameters and a new random state for
  every game.
- A `BotSpec` from `resolve(name)`, `BotSpec.load(path)`, or
  `BotSpec.from_bot(bot, name=...)`, which constructs a bot for each game.
- A factory that takes one positional random state and returns a new bot. Use this for
  bots whose parameters can't be read back; their instances are rejected.

```python
from flip_seven_bots.bots import ThresholdBot, resolve
from flip_seven_bots.bots.careful import CarefulBot
from flip_seven_bots.tournament import run_tournament

if __name__ == '__main__':
    bots = {f'careful {t}': CarefulBot(threshold=t) for t in range(15, 45, 5)}
    bots['baseline'] = ThresholdBot(threshold=30)
    bots['expected'] = resolve('expected')
    result = run_tournament(bots, games=100, random_state=42, jobs=2)
    print(result.summary)
```

With multiple workers (including the default `jobs=-1`), games run in separate
processes, so bot classes, factories, and rules must
be importable from a module, and scripts need the `if __name__ == "__main__"`
guard shown above.

A bot lasts for one game: it keeps any state between rounds, but not between
games. It can also override `on_game_start(seat, player_count, rules)` and
`on_game_end(view)`, which do nothing by default; the end hook runs only for a
game that finishes normally.

The `rollouts` helpers use the bot you supply for every seat and every sample.
Prefer a stateless rollout bot, or allow for its shared state and randomness
when interpreting the estimates.

## Tune DecisionBot

From the repository root:

```shell
uv run --group training python bots/training/decision.py --jobs 4
```

The trainer uses Optuna to search `losing_aggression` and
`winning_conservativeness` over `[0, 100]`. By default it runs 30 trials of
1,500 complete base-game games each, starting with `(0, 0)`. Every trial
uses the same schedule and plays against Threshold 20, Threshold 30, and
Expected Value. Optuna maximizes the mean smoothed win margin
(`sigmoid((my_score - best_opponent_score) / margin_scale)`, default scale 20
points); the 95% confidence bounds and split-tie win rate are stored with each
trial, not used as the objective.

The trainer then puts the three best distinct nonbaseline settings and
`(0, 0)` at the same table for one 10,000-game tournament on a fresh schedule.
It compares each finalist's split-tie win rate directly with the baseline's
using paired per-game differences and Bonferroni-adjusted intervals for 95%
family-wide confidence (98.33% intervals with three finalists). It recommends
the finalist with the largest win-rate gain whose lower bound is above zero, or
`(0, 0)` if none qualifies.
If there are no nonbaseline settings, validation is skipped.
The script prints the recommended TOML parameters without changing the preset
or running a follow-up tournament against the default opponents.

Reuse `--storage` (default `decision-study.sqlite3`) to resume the search or
increase `--trials` to extend it. Validation reruns on each invocation.
Each search trial and the finalist tournament show a game progress bar; use
`--quiet` to hide the bars.
Search trial headings and completion messages use the same `n/total` numbering,
counting completed trials from the saved study when resuming.
Use a fresh study file if you change the bot code, search objective, margin
scale, search game count, search random state, or opponents. See `--help` for
shorter smoke-run settings and the separate validation random state.

With the training dependency installed, Python callers running from the
repository root can use `from bots.training.decision import TrainingOptions, train`.
`train` returns the recommended
`(losing_aggression, winning_conservativeness)` tuple without parsing CLI
arguments; `TrainingOptions` fields match the command-line options.

## Train ReinforcementBot

Each run trains the weights for one table size (`--players`, default 2) and
replaces only that size's `weights_N` in the `--output` bot file, creating the
file with zero weights for the other sizes if it is missing. Train each size
separately, optionally warm-starting from a size already trained with
`--init FILE.toml --init-players M` (both required together; `FILE` may be the
same as `--output`). From the repository root:

```shell
preset=src/flip_seven_bots/bots/presets/reinforcement.toml
uv run --group training python bots/training/reinforcement.py \
  --players 2 --output $preset
for n in 3 4 5 6 7 8 9 10; do
  uv run --group training python bots/training/reinforcement.py \
    --players $n --init $preset --init-players $((n - 1)) --output $preset
done
```

The trainer uses PyTorch from the optional `training` group (CPU wheel on
Linux) to learn the win-probability model behind `ReinforcementBot` via
`TD(lambda)` value learning. Each update plays `--games-per-update` base-game
matches at the chosen table size in parallel across `--jobs` `torch`-free
worker processes (default `-1`: all CPUs, producing bit-identical results to
`--jobs 1`). The default scales with table size, from 256 games at 2 players to
64 at 10, keeping about 17,500 table states per update
(`DEFAULT_GAMES_PER_UPDATE`). Learner seats explore via a Boltzmann
distribution whose temperature falls linearly from `--tau-start` (default
`0.06`, or `0.03` when warm-starting) to `--tau-end` over `--anneal-updates`
updates (using `--explore-flip-samples`, default 16, during noisy `Flip Three`
exploration while keeping 64 samples at inference). Half of training tables mix
one or two learners with `decision`, `ev-bonus`, `expected`, `threshold-20`,
`threshold-30`, and archived learner snapshots (saved every `--snapshot-every`
updates, keeping `--archive-size`); the rest are majority or full self-play.

States are recorded for each learner at decision points and clean round
boundaries, matching the states queried by one-step lookahead. Targets blend
one-step bootstrap predictions from an exponential moving-average target model
(`--ema-decay`) with terminal split-tie win credit (`1/k` for a `k`-way tie)
using `--td-lambda`. Because `lambda` decays once per recorded state and a
round records about four states per player, the default depends on table size
(`DEFAULT_TD_LAMBDA`: `0.97` at 2 players up to `0.994` at 10), keeping the
`1 / (1 - lambda)` horizon near four rounds. The model is a single 15-feature
logistic weight vector, rounded to six significant digits on output.

Checkpoints are written atomically to `--checkpoint` (default
`reinforcement-<players>p.pt`, git-ignored) every `--checkpoint-every` updates
and at completion. Rerun with the same checkpoint and a larger `--updates` to
continue; `--anneal-updates` keeps the exploration schedule fixed across
resumptions, and changing protocol settings (including the table size and
warm-start weights) raises an error. Every `--eval-every` updates (`0` to
disable), the averaged model is scored on a fixed development schedule
(`--development-games`, default 1,000, seeded from `--random-state`), keeping
the top `--finalists` alongside the final averaged model.

Only the single best development candidate is evaluated on held-out schedules
(`--validation-random-state`), keeping held-out confidence intervals unbiased.
Validation reports the paired split-tie win-rate and rating differences versus
`decision` over `--validation-games` (default 5,000), passes the gate when both
intervals are above zero, prints the selected `weights_N`, and optionally
writes it into `--output FILE.toml`.

For a quick end-to-end smoke check:

```shell
uv run --group training python bots/training/reinforcement.py \
  --players 3 --updates 2 --anneal-updates 4 --games-per-update 4 \
  --eval-every 2 --development-games 2 --validation-games 6 \
  --checkpoint scratch/reinforcement-smoke.pt \
  --output scratch/reinforcement-smoke.toml --jobs 1 --quiet
```

From Python (running from the repository root),
`from bots.training.reinforcement import TrainingOptions, train` returns the
selected weight tuple for `TrainingOptions.players` directly.

## Debug a game

Press F1 in the game window to save a bug report, then rebuild the game with
`uv run flip7 replay REPORT --moves N`, or from Python with
`flip_seven_bots.game.replay.replay` and inspect the returned `Game`. Reports
include the hidden deck order, so they reveal upcoming cards.
