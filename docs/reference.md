# Flip 7 reference

The complete description of the game rules, windows, options, and Python APIs.
For setup and step-by-step guides, start with the [README](../README.md).

- [Interfaces at a glance](#interfaces-at-a-glance)
- [Project layout](#project-layout)
- [Game modes](#game-modes) and [included bots](#included-bots)
- [Playing games](#playing-games): windows, options, Python, and bug reports
- [Writing bots](#writing-bots): decisions, moves, views, and lookahead
- [How the engine works](#how-the-engine-works): state, rules, and undo
- [Running tournaments](#running-tournaments) and
  [how ratings work](#how-ratings-work)

## Interfaces at a glance

| Task | Window (Pygame) | Terminal | Python |
| --- | --- | --- | --- |
| Play a game | `flip7 play` | `flip7 trace` (prints a game between bots) | `simulation.play_game`, `game.Game` |
| Run a tournament | `flip7 tournament` | `flip7 tournament --games N`, `flip7 compare` | `tournament.run_tournament`, `play_tournament` |
| Rebuild a reported game | | `flip7 replay` | `game.replay.replay` |

Options given to `flip7 play` configure the window; human players always play
in the window. Run every command with `uv run`; each accepts `--help`. The
[commands guide](cli.md) summarizes them all.
To launch the game window from Python without parsing CLI arguments, pass a
`gui.play.options.Options` instance to `gui.play.app.main`.

## Project layout

| Package | Contents |
| --- | --- |
| `flip_seven_bots.game` | Headless rules engine: `Game`, `GameView`, `Rules`, `VengeanceRules`, the `Bot` interface, cards, moves, and decisions; `game.replay` rebuilds reported games |
| `flip_seven_bots.bots` | The included bots, reusable `policies` and `rollouts`, bot `kinds`, and bot files (`BotSpec`, `resolve`); re-exports `Bot` |
| `flip_seven_bots.simulation` | `play_game` and `run` for playing bots against each other |
| `flip_seven_bots.tournament` | Tournaments, ratings, saved results, and tournament option parsing |
| `flip_seven_bots.gui` | Pygame windows: `play`, `tournament`, and shared components in `common` |
| `flip_seven_bots.cli` | The `flip7` command |

## Game modes

Three rule sets are supported, and every interface can select them:

| Mode | Window | Command line | Python |
| --- | --- | --- | --- |
| Flip 7 (base game) | Default | Default | `rules=None` (default) |
| With a Vengeance | Setup screen toggle | `--vengeance` | `rules=VengeanceRules()` |
| With a Vengeance, Brutal Mode | Setup screen toggle | `--brutal` | `rules=VengeanceRules(brutal=True)` |

Rules notes:

- Player IDs are zero-based seat indices. The dealer defaults to player 0, and
  the player to their left is dealt first.
- During the initial deal, a player frozen (or, in With a Vengeance, forced to
  stay by Just One More) before their turn to be dealt gets no deal card; they
  are already out of the round. A player hit with Flip Three or Flip Four
  before their turn is still active, so they are dealt a card as well. The
  rulebook allows for this, noting that after the deal some players may have
  no cards and others three or four.
- Ties for the highest final score produce multiple winners.
- A game seats 2 to 10 players, with the same rules and goal at every table
  size. Capping the table at 10 means the deck can never run out. The draw
  pile runs out only if every card is in front of a player, and each player
  holds at most seven number cards. With 12 or more players, the table could
  hold every number card and leave nothing to draw. The rulebooks allow up to
  18 players with one deck.
- Staying requires at least one card in your hand, in both games. The base
  rulebook says so; the With a Vengeance rulebook doesn't repeat it, but its
  definition of staying (turning your leftmost card sideways) assumes it.
- In With a Vengeance, the Zero affects the round score, not accumulated
  points. A duplicate number received through a swap or steal causes a bust.
  A modifier drawn during a Flip Four that nobody has received when a Flip 7
  ends the round is discarded and affects no score.
- In With a Vengeance, an Unlucky 7 doesn't discard a modifier that was
  revealed earlier in the same Flip Four and is still waiting to be played.
  You play that modifier on any player afterwards, as usual. The Unlucky 7
  discards only the number and modifier cards "in front of you", which we
  read as your hand.
- A busted player's cards are face down and out of play, so Swap, Steal, and
  Discard cannot choose them. Stayed players' cards can still be chosen.
- In Brutal Mode, a player who gets Flip 7 can take the bonus or subtract it
  from another player. A busted player scores only their modifiers, so
  modifiers can make their round score negative, whether received before or
  after the bust. A player holding the Zero who hasn't busted still scores
  zero, even with negative modifiers.

## Included bots

| Bot | Kind | Presets (command line and setup screens) | Strategy |
| --- | --- | --- | --- |
| `RandomBot` | `random` | `random` | Picks a random legal move |
| `ThresholdBot` | `threshold` | `threshold-20`, `threshold-30`, `threshold-40` | Hits until its round score reaches the threshold |
| `ExpectedValueBot` | `expected` | `expected` | Hits only if one more card is expected to raise its round score |
| `EVWithBonus` | `ev-bonus` | `ev-bonus` | Like `ExpectedValueBot`, but adds `value_n` to each non-busting hit outcome that leaves it holding `n` number cards |
| `DecisionBot` | `decision` | `decision` | Adjusts hit/stay for the standings and uses specific policies for base-game action cards |
| `NileBot` | `nile` | `nile` | Picks the move whose resulting state has the best learned win probability, from one-step lookahead |

New model bots are named after monitor lizard species (genus *Varanus*),
because "monitor" has seven letters, like Flip 7. `NileBot`, the first,
is named for the Nile monitor (*Varanus niloticus*). The basic legacy bots
were not given the honor of monitor-derived names.

All of them support every decision in every game mode. The command line and
setup screens take a bot by name or by the path of a bot file; `flip7 bots`
lists the names. For another threshold, save a bot file (see
[Write and test a bot](writing-bots.md#2-register-it-and-save-a-bot-file)) or
use `ThresholdBot(threshold=score)` from Python.

`DecisionBot` uses **live scores** (banked points plus current round scores).
Its two settings, `losing_aggression` and `winning_conservativeness`, are
nonnegative point weights, both defaulting to 0. It hits when this expression
is positive or when staying is illegal:

```text
expected hit score - current round score
    + (1 - P(bust)) × normalized lag × losing_aggression
    - P(bust) × normalized lead × winning_conservativeness
```

Lag and lead compare the bot to its highest-scoring opponent, divided by the
game's target score and capped at 1. The bot freezes itself if it would stay;
otherwise it freezes the eligible opponent with the highest live score. It
gives a duplicate Second Chance to the eligible opponent with the lowest live
score. For Flip Three it chooses the target that maximizes its expected live
score minus the highest opponent expected live score. It evaluates a target
exactly if its tree takes at most 64 simulated draws; otherwise it estimates
scores using 64 reproducible sequences drawn without replacement. The
approximation can pick a different target when scores are close.
The evaluation stops after the three
draws (or an early bust or Flip 7); it does not play out deferred actions or
future turns. Tied targets use legal move order. Vengeance-only target choices
prefer the first eligible opponent; card picks and Brutal bonus decisions use
the first legal move.

`NileBot` is trained by reinforcement learning. It takes nine weight tuples,
`weights_2` through `weights_10`, one for each table size. Each holds 15
floats, listed in
`bots.nile.FEATURE_NAMES`, for a logistic model of split-tie win
probability from public state features: live-score margins and endgame cliffs,
natural draw survival, `Second Chance` shields, hand progression toward Flip 7,
unbanked exposure, remaining deck richness, and race-weighted opponent threats.
Finished games are valued exactly (`1/k` for a `k`-way tie, `0` for a loss).
To decide a hit or stay, or a Freeze, Flip Three, or `Second Chance` target in
the base game, the bot evaluates each option with exact one-step rules
lookahead (resolving immediate self-Freeze and duplicate `Second Chance`
choices, and using `policies.flip_three_outcomes` with the 64-draw exact budget
and 64-sample fallback for Flip Three). Exact hit/stay ties favor staying, and
tied targets use legal move order. Its play is deterministic and requires no
PyTorch at runtime. Variant-only decisions in With a Vengeance and Brutal Mode
use `DecisionBot`'s fallbacks. The bundled `nile` preset holds weights trained
separately for each table size; see
[Train NileBot](writing-bots.md#train-nilebot) to retrain them.

## Playing games

### In a window

```shell
uv run flip7 play
```

The setup screen starts with a player named Human and the Nile, Decision, and
Expected value bots. Choose the game mode, edit player names, click a
player's bot to cycle through Human and the available bots, add or remove
seats (up to ten), then press Start. Click a name to edit it; Ctrl+A clears
the field.

During play:

- Use the buttons or their keyboard shortcuts to hit or stay.
- When an action card needs a target, click a highlighted player, or press
  their seat number (shown on each board; the tenth seat is 0).
- For Swap, Steal, and Discard, click a highlighted card. Swap needs two cards
  from different players.
- Press L to see the whole game's history, and L or Escape to close it.
- Press Escape or close the window to quit.

Every card is public, so several humans can share the screen and take turns,
and a table of only bots can be watched. Bot decisions take at least one second
each, and play waits for the dealing animations to finish.

Each hand is a row of cards: modifiers and action cards first, then number
cards, each sorted by value. Large hands overlap like a fanned hand, with each
card's corner label still visible. Up to three players are stacked in one
column; larger tables use two columns, filled top to bottom. A player's total
score appears beside their live round score, which excludes any Flip 7 bonus.
The activity panel shows the latest draws and decisions, and a summary appears
after each round.

### From the command line

By default, giving options to the same command skips the setup screen and
starts the game immediately. Use `--setup` to configure the supplied settings
in the window, or `--no-setup` to skip setup explicitly:

```shell
uv run flip7 play --human Ann --human Ben --bot threshold-20
uv run flip7 play --vengeance --human Ann --bot random
uv run flip7 play --brutal --random-state 7
```

| Option | Effect |
| --- | --- |
| `--human NAME` | Add a human player |
| `--bot [NAME=]BOT` | Add a bot by name or `.toml` path (see [Included bots](#included-bots)) |
| `--vengeance`, `--brutal` | Choose the game mode |
| `--random-state N` | Make the decks repeatable (bots keep their own randomness) |
| `--bug-dir PATH` | Folder for bug and crash reports (default `bug_reports`) |
| `--setup`, `--no-setup` | Show or skip the setup screen explicitly |

Seats are filled in the order given, from 2 to 10 players. With only a mode flag,
the default players are used.

### From Python

`play_game` plays one game between bots and returns the finished `Game`:

```python
from flip_seven_bots.bots import RandomBot, ThresholdBot
from flip_seven_bots.game import VengeanceRules
from flip_seven_bots.simulation import play_game

result = play_game(
    [ThresholdBot(threshold=30), RandomBot(random_state=1), ThresholdBot(threshold=40)],
    random_state=123,  # for the deck; independent of the bots' random states
    rules=VengeanceRules(),  # omit for the base game
)
print(result.winners)
print([player.total_score for player in result.players])
```

For finer control, create a `Game` yourself. A game holds one bot per seat,
or `None` for a human:

```python
from flip_seven_bots.bots import ThresholdBot
from flip_seven_bots.game import Game

game = Game(
    3,
    random_state=123,
    bots=[None, ThresholdBot(threshold=25), ThresholdBot(threshold=30)],
)
game.play_bots()  # bots decide until a human (seat 0) must, or the game ends
print(game.decision)  # for example HitOrStay(player=0, can_stay=True)
game.apply(game.legal_moves[0])  # seat 0's move
```

- `simulation.run(game, stop=...)` lets a game's bots play until it ends or
  `stop(game)` becomes true; every seat that decides needs a bot.
- `game.decision` and `game.legal_moves` describe the pending decision;
  `game.players`, `game.score(seat)`, `game.round_number`, `game.last_round`,
  and `game.winners` describe the table.
- `game.undo()` takes back the latest move and everything that followed from
  it, including draws; making the same move again draws the same cards.
- `game.history` lists every public event so far: `RoundStarted`, `CardDrawn`,
  `MoveChosen`, `DiscardShuffled`, and `RoundEnded`.
- `game.view(seat)` returns a [view](#views) like the ones bots receive.

Options:

- `Game(..., dealer=N)` chooses the dealer.
- `Rules(target_score=..., flip_seven_bonus=...)` changes the target score or
  the Flip 7 bonus. To change the deck or the scoring, subclass `Rules` (or
  `VengeanceRules`) and override `build_deck()` or `score_cards(player)`; bug
  reports can't replay games with such rules.
- `Game(..., deck=Deck.stacked(cards))` deals cards in a fixed order, which is
  useful in tests.

A game raises an error if `simulation.run` exceeds 100,000 decisions (for
example, with custom rules that make the target score unreachable), or if a
custom deck runs out with no discarded cards to reshuffle.

### Bug reports

In the game window, press **Report bug** (or F1) to pause and describe a
problem. Enter saves the message with the game's full state, including the
hidden deck, to a timestamped Markdown file in `bug_reports/` (change it with
`--bug-dir`). If the game crashes, a report with the error is written there
automatically.

Each report ends with replay data, so the game can be rebuilt in a test:

```python
from flip_seven_bots.game.replay import replay

game = replay('bug_reports/2026-11-21_16-30-05.md')
```

## Writing bots

### The bot interface

A bot subclasses `Bot` and implements `choose(view)`, returning one of
`view.legal_moves`. `view.decision` says what is being decided, and
`view.seat` is the seat deciding:

| Decision | When | Moves |
| --- | --- | --- |
| `HitOrStay` | On a player's turn | `Hit()`, and `Stay()` if `can_stay` |
| `ChooseTarget` | An action card needs a target; has the `card` and eligible `targets` | `Target(seat)` |
| `ChooseCard` | With a Vengeance: Swap, Steal, or Discard picks a card | `PickCard(owner, index)` |
| `FlipSevenBonus` | Brutal Mode: a player got Flip 7; has eligible `targets` | `TakeBonus()`, or `Target(seat)` to subtract the bonus from that seat |

Every decision has a `moves` tuple, and helper methods that build moves:
`hit()`, `stay()`, `choose(...)`, `take()`, and `penalize(target)`.

For `PickCard`, `index` indexes the owner's `cards` in hand order. Swap uses
two such decisions; during the second, `decision.first` is the card already
picked.

A bot can also override `on_game_start(seat, player_count, rules)` and
`on_game_end(view)`, which do nothing by default.

### Views

`choose` receives a `GameView`: the bot's own copy of the public game. It
doesn't contain the deck order, and nothing a bot does to it affects the real
game, so a bot can explore freely.

- `view.players[seat]` has the player's `cards`, `unresolved`, `status`, and
  `total_score`. Treat these as read-only; change the view only through its
  methods.
- Cards still held after a player stays or busts remain visible, because they
  were revealed earlier in the round.
- Action and modifier cards a player has drawn but not yet resolved are in
  that player's `unresolved`, not `cards`, and do not affect any score.
- `view.score(seat)` is a player's in-progress round score, without any Flip 7
  bonus.
- `view.last_round` has the most recently completed round's scores, including
  any Flip 7 bonus.
- `view.draw_pile` lists the undrawn cards in a fixed sorted order, and
  `view.discard` the discard pile, oldest first.

### Building a bot

The intended structure is to match on the decision and hand each case to a
reusable function from `bots.policies` (simple rules) or `bots.rollouts`
(simulation). These functions take any randomness as an explicit `rng`, and
leave the view as they found it.

```python
from random import Random

from flip_seven_bots.bots import Bot, ThresholdBot, policies, rollouts
from flip_seven_bots.game import Card, CardType, ChooseTarget, GameView, HitOrStay, Move


class MyBot(Bot):
    def __init__(self, *, random_state: int | None = None) -> None:
        self.rng = Random(random_state)

    def choose(self, view: GameView) -> Move:
        decision = view.decision
        match decision:
            case HitOrStay():
                return policies.stay_at_threshold(view, decision, 25)
            case ChooseTarget(card=Card(kind=CardType.FLIP_THREE)):
                return rollouts.best_move(
                    view, ThresholdBot(threshold=25), samples=50, rng=self.rng
                )
            case ChooseTarget():
                return policies.prefer_opponent(decision)
            case _:
                return policies.first_legal(view)
```

### Looking ahead

The deck order is the only hidden information. A view lets a bot try a move,
look at the result, and take it back:

- `view.apply(move)` makes the pending decision's move. Cards are not drawn
  automatically: while `view.card_for` names a seat, supply the next card with
  `view.deal(card)`, sample one with `view.draw(rng)`, or draw until the next
  decision with `view.advance(rng)`.
- `view.next_cards()` lists each card the next draw could be, with its number
  of copies, for exact expected values. When the draw pile is empty, these are
  the discard pile's cards, which the next draw reshuffles.
- `with view.trial():` rolls back every change on exit, even after an
  exception. For explicit control, use `mark = view.mark()` and
  `view.rollback(mark)`.
- `view.pin_deck(rng)` fixes an imagined order for the whole draw pile and its
  reshuffles. After a rollback the same cards come up again, so several moves
  can be compared on identical futures. While a deck is pinned, `draw()` takes
  from it and `deal(card)` is not allowed.
- `view.play(bots, rng, until='round')` plays forward with `bots[seat]`
  deciding for each seat, until the current round ends (before the next deal)
  or, with `until='game'`, the game ends. Cards come from the pinned deck or
  are sampled with `rng`. Anything a simulated bot leaves behind in the view is
  undone before its move is made.

A move can end the round by itself, for example when the last active player
stays; compare `view.round_number` with its value from before the move.

`ExpectedValueBot` hits only when the expected round score after one more card,
averaged over `next_cards()` and scored by the rules, beats its current score
(`policies.expected_hit_score`). `EVWithBonus` passes its `value_1` to
`value_6` as that function's `bonuses`, adding `value_n` to each outcome that
leaves it, not busted, holding `n` number cards, more than before. For any decision, `rollouts.best_move` instead
pins one imagined deck per sample, plays each move to the end of the round, and
picks the move with the best average margin over the leading opponent. Every
move is evaluated on the same decks. The example bot above uses it for Flip
Three targets.

## How the engine works

This section is for contributors changing the engine.

- `GameState` holds public facts only: the players, which cards are in the
  draw pile (but not their order), the discard pile in order, the round,
  dealer, queued effects, what the game is waiting for, and the results.
- Every change to the state goes through a small primitive on `GameState`
  that records how to reverse it in a journal. The journal is both the means
  of undo and the public history, so the two cannot drift apart. Changing the
  state any other way breaks undo silently.
- `Rules` and `VengeanceRules` hold all game logic. `rules.step(state, input)`
  takes one input, a seat's move or the card just drawn, applies it, and runs
  automatic effects until the state waits for a decision, a card, or nothing
  because the game is over. Variants differ by overriding methods.
- `Deck` holds the real draw order. `Game` deals from it whenever the state
  waits for a card, and `Game.undo()` rolls back both the state and the deck.
  A view never holds the real deck; bots supply cards themselves.
- Bots are held by `Game`, one per seat, never by the state, which stays pure
  public data.

## Running tournaments

A tournament plays many games between named bots and rates them. Each game
seats a number of bots (default: all of them, up to the 10-player limit in
[Rules notes](#game-modes)), chosen and ordered at random.

### From the command line

```shell
uv run flip7 tournament --bot random --bot careful=threshold-40 \
    --bot expected --games 200 --players-per-game 3 --random-state 1 --output results
```

This shows a progress bar, prints the summary with each rating's 95% interval,
and, with `--output`, saves `games.csv`, `summary.csv`, `differences.csv`, and `settings.json`.

| Option | Effect |
| --- | --- |
| `--bot [NAME=]BOT` | Add a bot by name or `.toml` path (see [Included bots](#included-bots)); duplicate names are numbered. Default lineup: Nile, Decision, Expected value, and Threshold 30 |
| `--games N` | Number of games (default 1000) |
| `--players-per-game N` | Bots seated in each game (default: all, up to 10) |
| `--random-state N` | Random state for seating, decks, and bots |
| `--jobs N` | Number of game workers for parallelization (default -1: all available CPUs; use 1 for no parallelization) |
| `--gui` | Use the tournament window even when options are given |
| `--setup`, `--no-setup` | Show or skip setup explicitly (with `--gui`) |
| `--vengeance`, `--brutal` | Choose the game mode |
| `--output DIR` | Save results and settings in this folder |
| `--quiet`, `--plots` | Hide progress or save HTML plots (`--plots` requires `--output`) |
| `--k-factor K`, `--k-half-life N`, `--constant-k`, `--initial-rating R` | Elo settings (see [How ratings work](#how-ratings-work)) |

### In a window

```shell
uv run flip7 tournament
```

The window defaults to 1000 games with Nile, Decision, Expected value, and
Threshold 30. The setup screen lets you choose the game
mode, number of games, players per game, random state, workers, and up to ten bots;
click a bot to cycle through the available names. **Add bot** adds a Nile row. Tournament
options run in the terminal unless you add `--gui`. To prefill setup instead
of starting immediately, use `--gui --setup` with your options.

While it runs, the window shows a progress bar, live standings by Elo, and an
Elo chart. **Stop** schedules no more games and waits for those in progress.
Once the run finishes or is stopped, the chart adds dashed lines for the fitted
ratings and error bars for their 95% confidence intervals, when available. The
final standings rank bots by fitted rating. Afterwards:

- With `--output DIR`, results are saved there automatically. Otherwise,
  **Save results** writes them to a timestamped folder in
  `tournament_results/`.
- **New tournament** returns to setup.

### From Python

```python
from flip_seven_bots.bots import ExpectedValueBot, RandomBot, ThresholdBot
from flip_seven_bots.tournament import run_tournament

result = run_tournament(
    {
        'random': RandomBot(random_state=1),
        't25': ThresholdBot(threshold=25),
        'ev': ExpectedValueBot(),
    },
    games=100,
    random_state=0,
)
print(result.summary)  # games, wins, win_rate, mean_place, mean_score,
# rating, rating_low, rating_high, elo
result.games  # per game and player: seat, score, place, won, Elo
result.differences.loc[('ev', 't25')]  # rating gap with its interval

result.plot_ratings().show()  # each rating with its confidence interval
result.plot_elo().show()  # Elo history, with final ratings and intervals
```

The plot methods return Plotly figures, which display directly in a notebook.
In the Elo chart, each bot's final rating is a dotted line inside a shaded band
for its interval; click a bot in the legend to hide or show all three.

`run_tournament` takes the same settings as the command line:
`players_per_game`, `rules`, `random_state`, `jobs`, `k_factor`, `k_half_life`, and
`initial_rating`, plus `confidence` (default 0.95) for the rating intervals. A
progress bar shows the current leader; pass `progress=False` to hide it.

The tournament creates a fresh bot for every game, with a random state drawn
from the tournament's `random_state`. Pass bots that store each `__init__` argument as a same-named attribute
as instances, which serve only as prototypes for `fresh`; bot files as a `BotSpec` from `resolve` or
`BotSpec.load`; and other bots as factories taking a random state (see
[Write and test a bot](writing-bots.md#experiment-from-python)).

`play_tournament` takes the same settings but returns an iterator yielding a
`GameRecord` in game order, for showing progress or stopping early. Multiple
games may be in flight when multiple workers are used (including the default
`jobs=-1`); close the iterator if stopping early.
`TournamentResult.from_records` builds the result tables from the records.

### How ratings work

Every game is scored as all of its pairwise matches: the better place wins and
tied scores draw. Two ratings are computed from these, on the same Elo scale:

- **`rating`** (the summary's ranking) is a Bradley-Terry fit to all games at
  once: the model Elo assumes, fitted by maximum likelihood with Newton's
  method. It doesn't depend on game order and becomes more precise as games
  are added, which suits bots that never change. The bots that played average
  `initial_rating`, and each pair gets one virtual drawn game so ratings stay
  finite. `rating_low` and `rating_high` bound a confidence interval from a
  cluster-robust (sandwich) standard error. It treats each game as one
  independent unit, so the related pairwise results within a game aren't
  counted as separate evidence. `confidence` must be between 0 and 1, exclusive.
  Intervals are empty with fewer than two games.
  Each interval bounds a rating relative to the players' average, so don't
  compare two bots by checking whether their intervals overlap.
  `result.differences` has one row per ordered pair of bots that played
  (`player`, `opponent`), with the `difference` in rating and its
  `difference_low` and `difference_high` bounds. These use the variance of
  the difference itself, which accounts for the correlation between the two
  ratings. `PairwiseResults.fit_with_covariance` returns the full covariance
  matrix, and `rating_intervals` and `rating_differences` turn it into intervals.
- **`elo`** is an online Elo rating updated after every game, shown in
  `result.games` and the tournament window's chart. Each player's change is
  their K-factor divided by `n - 1`, times the sum of actual minus expected
  results, so two-player games use standard Elo. The K-factor starts at
  `k_factor` and shrinks to `k_factor * h / (h + games played)`, where `h` is
  `k_half_life` (default 50), so ratings settle instead of drifting. Use
  `k_half_life=None` (`--constant-k`) for a constant K.

Ratings assume a bot's strength doesn't depend on its opponents or the table
size, which may not hold in Flip 7. Only compare ratings between tournaments
that use the same number of players per game.
