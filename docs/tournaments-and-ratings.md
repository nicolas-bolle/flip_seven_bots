# Tournaments and ratings

A tournament plays many complete games between named bots and rates them.

## Run a tournament

```shell
uv run flip7 tournament --bot random --bot careful=threshold-20 \
    --games 500 --random-state 7 --jobs 4 --output results
uv run flip7 compare expected threshold-30 --games 500 --random-state 7
uv run flip7 tournament  # open the setup window
```

From Python, use `run_tournament`, or `play_tournament` to receive games as
they finish; see the [reference](reference.md#running-tournaments) for every
setting.

## Read the results

The tournament window shows live Elo and standings, with separate columns
for wins and win percentage (shown to one decimal place). When the run
finishes, the standings show the fitted rating and its 95% interval.

The summary has one row per bot, ranked by `rating`:

- `rating`, with its 95% interval: the main result. It considers all games at
  once, so game order doesn't matter. Add games to narrow the intervals.
- `elo`: an online Elo updated after each game, useful for watching a run
  progress. It depends on game order, so prefer `rating` for conclusions.
- `wins`, `win_rate`, `mean_place`, and `mean_score`: raw results. Tied winners
  each count a win; in the ratings, tied places count as draws.

To compare two bots, use `result.differences` (or `differences.csv`): the
rating gap for each pair with its own 95% interval. Overlapping rating intervals
aren't the right test, because the two ratings are correlated. If a gap's
interval includes zero, the bots are indistinguishable so far.

Ratings assume a bot's strength doesn't depend on its opponents or the table
size, so only compare ratings from tournaments with the same players per game.
See [How ratings work](reference.md#how-ratings-work) for the calculations.

## Reproducibility

Each game seats bots in a random order and builds a fresh bot for each seat
from the tournament's random state. Bots keep state between the rounds of a game, but
not between games.

With `--random-state`, a tournament repeats exactly: the random state controls
seating, decks, and every bot's random state. Changing `--jobs` doesn't change
the results, because games are rated in schedule order rather than finishing
order. This requires bots to draw all randomness from their `random_state`; a
bot that uses another random source must seed it itself. Without a random
state, the run can't be repeated, even from saved settings.

`--output` saves `settings.json` with the random state, settings, and source revision,
so a saved run records how to reproduce it. Each bot is recorded by the name or
path it was given with and a SHA-256 hash of its file, which shows whether a
bot file has changed since; a bot passed from Python is recorded by its
`repr`.

## Parallel runs

`--jobs N` (or `jobs=N` in Python) plays games in `N` worker processes. The
default, `-1`, uses all available CPUs, up to the number of games; `1` runs
games sequentially in the current process. Parallel runs require picklable bot
factories and rules. At most one game per worker is in flight. Errors in a
worker stop the tournament and are reported rather than retried. Stopping the
window waits for games in progress, and the results include only the games
finished before stopping.
