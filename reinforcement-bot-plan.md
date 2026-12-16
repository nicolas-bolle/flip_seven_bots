# Plan: `ReinforcementBot` and value-based RL training

Status: draft design, not yet implemented. Delete this file once the work is
merged and the guides ([writing-bots.md](./writing-bots.md),
[reference.md](./reference.md)) are updated.

## Goal

Build a new bundled bot, `ReinforcementBot` (`kind = "reinforcement"`), trained
with value-based reinforcement learning (`TD(λ)`) to outperform `DecisionBot`
(`decision.toml`) in base Flip 7 across every legal table size (`2..10`
players), while keeping deterministic play, readable TOML-only parameters, zero
new runtime dependencies, and clean fallbacks for With a Vengeance and Brutal
Mode.

After this work:

- `ReinforcementBot` is registered as `kind = "reinforcement"` and bundled as
  the `reinforcement` preset (`src/flip_seven_bots/bots/presets/reinforcement.toml`).
- Its parameters are **135 floats** stored directly in TOML: nine 15-element
  `tuple[float, ...]` vectors (`weights_2` through `weights_10`), one per legal
  table size (`MIN_PLAYERS_PER_GAME = 2` to `MAX_PLAYERS_PER_GAME = 10`).
- At runtime, `ReinforcementBot` evaluates legal base-game moves (`HitOrStay`
  and `ChooseTarget` for `Freeze`, `Flip Three`, and `Second Chance`) by
  combining exact 1-step rules lookahead (`GameView.trial()`,
  `GameView.next_cards()`) with a learned win-probability value function
  $V_n(s) = \sigma(w_n \cdot \phi(s))$.
- `bots/training/reinforcement.py` trains the weights in PyTorch using
  self-play + preset-league games and `TD(λ)` forecasted-win targets, then
  validates candidates on held-out tournament schedules against `decision.toml`
  and the default lineup.

## Out of scope

Do not build these in this iteration; see [Deferred work](#deferred-work):

- A multi-layer neural network or `.npz` array parameters (reserved for a
  future architecture once this linear-lookahead baseline is established).
- Learned policies or custom features for With a Vengeance / Brutal Mode cards
  (`Swap`, `Steal`, `Discard`, `Flip Four`, `Just One More`, `FlipSevenBonus`);
  those decisions use the same deterministic fallbacks as `DecisionBot`.
- Online learning during tournaments or `flip7 play` (bot weights remain
  read-only and deterministic at play time).
- Deep multi-turn Monte Carlo Tree Search across opponent turns.

## Decisions and why

| Decision | Reason |
| --- | --- |
| Value model $V_n(s)$ + exact 1-step lookahead instead of separate policy heads | `GameView.next_cards()` and `GameView.trial()` already compute exact card-draw probabilities and rules transitions. One learned state-value function unifies `HitOrStay`, `Freeze`, `Flip Three`, and `Second Chance` around **win probability** instead of raw point heuristics. |
| 15 features $\times$ 9 table sizes = 135 floats in `.toml` (`weights_2..weights_10`) | Fits cleanly in a ~1 KB readable `.toml` file with no `.npz` sidecar (`bots/kinds.py` supports `tuple[float, ...]`), avoids cramming distinct effects (such as `Second Chance` shields vs. natural deck survival, 4–5 vs. 6 number cards, unbanked `Flip Three` exposure, and remaining deck richness) into hardcoded ratios, specializes strategy from 2-player heads-up through 10-player tables, and keeps per-move evaluation at sub-microsecond pure-Python tuple math. |
| Hierarchical sharing $w_n = w_{\text{shared}} + \Delta w_n$ during training, exported flat | Rare or crowded table sizes (`7..10`) share core Flip 7 knowledge via $w_{\text{shared}}$ while learning per-size adjustments $\Delta w_n$, then fold into plain `weights_n` tuples when saved to TOML. |
| `TD(λ)` value-based RL toward split-tie game wins (`+1/k` win, `0` loss) | Avoids perverse hand-crafted point rewards while cutting multi-round card-draw variance relative to pure end-of-game Monte Carlo ($\lambda = 1$). Making `td_lambda` configurable also allows direct $\lambda < 1$ vs. $\lambda = 1$ comparison. |
| Mixed league training (self-play + presets + past RL checkpoints) | In 3–10 player Flip 7 (non-zero-sum), pure self-play can over-adapt to its own round pace; training exclusively against fixed presets can overfit to their blind spots. Mixing both yields a stronger all-around bot. |
| Stochastic Boltzmann exploration in training, strict `argmax` in `choose()` | Exploration discovers underestimated lines during training; deterministic `argmax` at inference maximizes strength and satisfies the fixed-`random_state` reproducibility tests in `tests/test_bots.py`. |
| Add `torch` to `[dependency-groups] training` only | Keeps the core package lightweight (NumPy + stdlib at runtime) while providing clean autograd, `AdamW`, and a reusable training loop for future neural architectures. |

---

## Design

### 1. Bot interface and TOML representation

Module: `src/flip_seven_bots/bots/reinforcement.py`, registered in
`bots/kinds.py` as `'reinforcement'` and re-exported in `bots/__init__.py`.

```python
NUM_FEATURES = 15


class ReinforcementBot(Bot):
    """Use a learned per-table-size win-value model with one-step lookahead."""

    def __init__(
        self,
        *,
        weights_2: tuple[float, ...],
        weights_3: tuple[float, ...],
        weights_4: tuple[float, ...],
        weights_5: tuple[float, ...],
        weights_6: tuple[float, ...],
        weights_7: tuple[float, ...],
        weights_8: tuple[float, ...],
        weights_9: tuple[float, ...],
        weights_10: tuple[float, ...],
        random_state: int | None = None,
    ) -> None: ...
```

Validation rules in `__init__` (matching `writing-bots.md`):

- Each `weights_n` must have length `NUM_FEATURES` (`15`) and contain only
  finite floats (`math.isfinite`), raising `ValueError` otherwise.
- Store `self.weights_2 = weights_2` ... `self.weights_10 = weights_10` so
  `BotSpec.from_bot` and `fresh()` read them back directly, plus a lookup tuple
  indexed by `player_count` (`2 <= player_count <= 10`).
- `ReinforcementBot.zero()` (or `neutral()`) classmethod helper can construct
  an untrained baseline instance for tests and training initialization.

The saved preset `src/flip_seven_bots/bots/presets/reinforcement.toml` needs no
`.npz` file:

```toml
kind = "reinforcement"
name = "Reinforcement"
commit = "..."

[params]
weights_2 = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
# ... through weights_10
```

### 2. State evaluation: $V_n(\text{view}, \text{seat}) \in [0, 1]$

Given a `GameView` and the deciding player's `seat` at an $n$-player table:

1. **Exact terminal value**: If `view.is_finished` is `True`, return exact
   split-tie win credit without consulting the model:
   - `1.0 / len(view.winners)` if `seat in view.winners`, else `0.0`.
2. **Learned non-terminal forecast**: Otherwise compute the 15-element feature
   vector $\phi(\text{view}, \text{seat})$ and return the logistic sigmoid:
   $$V_n(\text{view}, \text{seat}) = \sigma\!\left(\sum_{j=0}^{14} w_{n, j}\,\phi_j(\text{view}, \text{seat})\right), \quad \sigma(z) = \frac{1}{1 + e^{-z}}$$
   Use numerically stable sigmoid handling for large $|z|$.

### 3. The 15 features $\phi(\text{view}, \text{seat})$

Let $i = \text{seat}$, opponents $O = \{p \in \{0, \dots, n - 1\} \mid p \neq i\}$,
and $T = \max(1, \text{view.rules.target\_score})$ (`200` in standard play).

For each seat $p$:

- Round score $r_p = \text{view.score}(p)$ and live cumulative score
  $\ell_p = \text{player}_p.\text{total\_score} + r_p$.
- Best opponent live score $\ell_{\max} = \max_{p \in O} \ell_p$, mean opponent
  live score $\bar{\ell} = \frac{1}{n - 1}\sum_{p \in O} \ell_p$.
- `in_round = any(p.cards or p.unresolved for p in view.players)`. (When the
  final active player stays or busts and `_end_round` immediately advances to
  `_start_round` of the next round, all hands are empty and `in_round` is
  `False`, zeroing in-round continuation features cleanly across round
  boundaries.)
- **Raw non-duplicate draw probability $s_p^{\text{raw}} \in [0, 1]$** when
  `in_round` and `player_p.is_active` (else `0.0`): using `view.next_cards()`,
  the fraction of drawable card copies that would not duplicate a number card
  already held by `player_p` (ignoring `Second Chance`).
- **Active `Second Chance` shield $c_p \in \{0.0, 1.0\}$**: `1.0` if `in_round`,
  `player_p.is_active`, and `Card(CardType.SECOND_CHANCE)` is in
  `player_p.cards`, else `0.0`.
- **Effective next-draw survival probability**
  $s_p = 1.0 \text{ if } c_p = 1.0 \text{ else } s_p^{\text{raw}}$ (`0.0` when
  not active in-round), and active number-card count $k_p = \text{player}_p.\text{number\_count()}$.
- **Remaining deck richness $d \in [0, 1]$**: over `(card, count)` in
  `view.next_cards()`, the copy-weighted mean positive printed value of number
  and `ADD` cards divided by `12.0` (clamped to `[0.0, 1.0]`).
- **Opponent race-relevance weight** $q_p \in (0, 1)$ for $p \in O$:
  $$q_p = \sigma\!\left(\frac{\ell_p - \max(\ell_i, \ell_{\max}) + 30}{30}\right)$$
  Weighting opponent in-round threats by $q_p$ ensures `Freeze` and duplicate
  `Second Chance` decisions distinguish a race leader sitting on `[2]`
  ($q_p \approx 0.73$) from a trailing player 120 points back sitting on `[2]`
  ($q_p \approx 0.05$).

The 15 features (all finite, dimensionless, and bounded across base, Vengeance,
and negative-score Brutal games):

| # | Name | Formula / Definition | Strategic role |
| --- | --- | --- | --- |
| 0 | `bias` | $1.0$ | Baseline win log-odds ($\approx \operatorname{logit}(1/n)$). |
| 1 | `lead_margin` | $\operatorname{clip}((\ell_i - \ell_{\max}) / T,\; -1.5,\; 1.5)$ | Live score lead or lag vs. the strongest opponent. |
| 2 | `field_margin` | $\operatorname{clip}((\ell_i - \bar{\ell}) / T,\; -1.5,\; 1.5)$ | Live score margin vs. the table average (separates 2nd behind one leader from trailing the pack in $3\text{–}10$p). |
| 3 | `endgame_lead` | $\sigma\!\left(\frac{\max(\ell_i, \ell_{\max}) - 0.85 T}{0.10 T}\right) \cdot \tanh\!\left(\frac{\ell_i - \ell_{\max}}{15}\right)$ | Ramps up sensitivity to point margin as the race approaches `target_score`. |
| 4 | `over_target_status` | `0.0` if $\max(\ell_i, \ell_{\max}) < T$; else `+1.0` ($\ell_i > \ell_{\max}$), `+0.25` ($\ell_i == \ell_{\max}$), or `-1.0` ($\ell_i < \ell_{\max}$) | Captures the sudden-death `target_score` cliff mid-round (forces desperate hits when trailing a 200+ opponent; rewards locking in a 200+ lead). |
| 5 | `my_raw_continuation` | $(s_i^{\text{raw}})^2$ | Natural multi-draw survival potential of `seat`'s hand without relying on a `Second Chance` shield (`0` once `STAYED`/`BUSTED` or between rounds). |
| 6 | `my_second_chance` | $c_i$ | Values the active one-time `Second Chance` bust shield separately from natural low-card survival. |
| 7 | `my_cards_4_or_5` | `0.5 * s_i` ($k_i = 4$), `1.0 * s_i` ($k_i = 5$), else `0.0` (when active in-round) | Mid-to-late hand build-up toward the Flip 7 bonus without forcing a fixed polynomial curve across 6 cards. |
| 8 | `my_cards_6` | $s_i$ if (`in_round` and `me.is_active` and $k_i = 6$) else `0.0` | One safe number draw away from +15 Flip 7 bonus and immediately ending the round. |
| 9 | `my_multiply_upside` | $s_i$ if (`in_round` and `me.is_active` and `MULTIPLY` in `me.cards`) else `0.0` | Continuation value of holding `×2` while able to draw additional number cards. |
| 10 | `my_unbanked_exposure` | $\operatorname{clip}(r_i / T,\; 0.0,\; 1.0)$ if (`in_round`, `me.is_active`, and any $p \in O$ is `ACTIVE`) else `0.0` | Vulnerability of unbanked `ACTIVE` points to opponent `Flip Three` draws (drops to `0` once `STAYED`, enabling learned self-`Freeze` and high-hand banking). |
| 11 | `deck_safe_ev` | $s_i \cdot d$ (`0.0` unless `in_round` and `me.is_active`) | Card-counting continuation value scaling with how rich the remaining draw pile is in high numbers and `+` modifiers. |
| 12 | `opp_active_continuation` | $\frac{\sum_{p \in O} q_p \cdot (1 + m_p)(s_p^{\text{raw}})^2}{\sum_{p \in O} q_p}$, with $m_p = \mathbb{I}[\text{MULTIPLY} \in p.\text{cards}]$ | Race-weighted natural remaining round upside (doubled by `×2`) of active opponents; guides `HitOrStay` against active leaders and `Freeze` targeting. |
| 13 | `opp_second_chance` | $\frac{\sum_{p \in O} q_p \cdot c_p}{\sum_{p \in O} q_p}$ | Race-weighted opponent `Second Chance` shield (steers spare `Second Chance` giveaways to low-threat seats and reflects `Flip Three` bust resistance). |
| 14 | `opp_flip7_threat` | $\max_{p \in O:\, p.\text{is\_active},\, k_p \ge 5} \left(q_p \cdot \frac{k_p - 4}{2} \cdot s_p\right)$ (else `0.0`) | Threat that a race-relevant active opponent at 5–6 number cards hits Flip 7 soon, ending the round and taking +15 (prioritizes freezing or Flip-Three-busting them). |

### 4. Decision policies and variant fallbacks

Shared deterministic helpers live in `bots/reinforcement.py` (or a dedicated
value-policy helper module imported by both `bots/reinforcement.py` and
`bots/training/reinforcement.py`), following `bots/policies.py` conventions:

1. **`HitOrStay`**:
   - If `not decision.can_stay`, return `decision.hit()` immediately without
     lookahead.
   - **Stay value $Q(\text{Stay})$**: Inside `view.trial()`, apply
     `decision.stay()` and compute $V_n(\text{view}, \text{seat})$.
   - **Hit value $Q(\text{Hit})$**: Over `(card, count)` in `view.next_cards()`,
     inside `view.trial()`:
     - `view.apply(decision.hit())` and `view.deal(card)`.
     - If `isinstance(view.decision, FlipSevenBonus)` (Brutal Mode), apply
       `TakeBonus()`.
     - If `view.decision` is `ChooseTarget(player=seat)` for `FREEZE` or
       `SECOND_CHANCE`, evaluate $\max_{t \in \text{targets}} V_n(\text{after Target}(t), \text{seat})$
       so lookahead accounts for both helpful action draws and forced
       self-freezes when `seat` is the lone active player.
     - Otherwise evaluate $V_n(\text{view}, \text{seat})$.
     - Weight by `count / total_copies`.
   - Choose `Hit()` if $Q(\text{Hit}) > Q(\text{Stay})$, else `Stay()`.

2. **`ChooseTarget`**:
   - If `len(decision.targets) == 1`, return `decision.moves[0]`.
   - **`CardType.FREEZE` and `CardType.SECOND_CHANCE`**: For each `target` in
     `decision.targets`, inside `view.trial()`, apply `decision.choose(target)`
     and score $V_n(\text{view}, \text{seat})$. Pick `argmax` (ties broken in
     seat order).
   - **`CardType.FLIP_THREE`**: Mirror `policies.best_flip_three_target` (exact
     branch enumeration up to `_FLIP_EXACT_DRAW_BUDGET = 64`, falling back to
     64 common-random-number sampled flips with `Random(0)`), replacing leaf
     `_lead(scores, seat)` with leaf $V_n(\text{view}, \text{seat})$ (resolving
     interrupting duplicate `Second Chance` via the same value target rule and
     `FlipSevenBonus` via `TakeBonus()`).
   - **All other targeted cards (With a Vengeance)**: `prefer_opponent(decision)`.

3. **`ChooseCard | FlipSevenBonus`**:
   - `first_legal(view)` (matching `DecisionBot`).

---

## Reinforcement Learning Pipeline (`bots/training/reinforcement.py`)

### 1. PyTorch model and target network

- Parameterize `HierarchicalValueModel(nn.Module)` with:
  - `shared: nn.Parameter` of shape `(15,)`
  - `delta: nn.Parameter` of shape `(9, 15)` (for table sizes `2..10`)
  - Effective weights for table size $n$: `w[n - 2] = shared + delta[n - 2]`.
- Maintain an exponential moving average copy `target_model` updated after each
  optimizer step ($\theta_{\text{target}} \leftarrow 0.99\,\theta_{\text{target}} + 0.01\,\theta$)
  for stable `TD(λ)` bootstrap targets.
- Optimizer: `torch.optim.AdamW` with zero weight decay on `shared` and small
  L2 regularization (e.g. `1e-3`) on `delta` so per-table-size offsets stay
  close to `shared` unless the data justifies diverging.

### 2. League matchmaking and trajectory collection

Run training in episodes grouped into rollout batches (e.g. `games_per_step = 64`
or `128` across table sizes `2..10`):

- **Table size sampling**: Sample $n \in \{2, \dots, 10\}$ (uniformly by
  default, so every `weights_n` vector receives steady updates).
- **Opponent pool**:
  - Bundled presets: `decision`, `ev-bonus`, `expected`, `threshold-20`,
    `threshold-30`.
  - Historical self-play archive: freeze a snapshot of `ReinforcementBot`
    every $K$ updates (keeping up to e.g. 8 past snapshots).
  - For each game, assign $1 \le m \le n$ seats to the exploring learner (e.g.
    50% mixed league tables with 1–2 learner seats, 50% majority/full self-play
    tables) and fill remaining seats from presets + archive snapshots.
- **Fast stepping & exploration**:
  - Step `Game` directly (using a shared read-only `GameView(game.state, game.rules, seat)`
    rolled back via `trial()`, avoiding `GameState.copy()` on every move).
  - For learner seats, compute action values $Q(a) \in [0, 1]$ for all legal
    moves (`len(moves) >= 2`). Sample move $a \sim \operatorname{softmax}(Q / \tau)$
    with temperature $\tau$ annealed linearly/cosine from `tau_start = 0.06` to
    `tau_end = 0.01`.
  - Record feature vectors $\phi(s_t) \in \mathbb{R}^{15}$ (with table size $n$)
    for each learner seat $i$ **after each move in the game** (not only when
    `current_player == i`), including the clean round-boundary state
    (`in_round == False`, before dealing the next round's opening cards)
    whenever a move ends an unfinished round. That way the training
    distribution matches every state family queried by 1-step lookahead:
    `ACTIVE` mid-round states, `STAYED` states while opponents continue
    drawing, `BUSTED` states, and fresh round boundaries.

### 3. `TD(λ)` forecasted-value targets and loss

When a game finishes with `winners = game.winners`:

- Each learner seat $i$ receives terminal split-tie win reward:
  $$z_i = \begin{cases} \dfrac{1}{|\text{winners}|} & \text{if } i \in \text{winners} \\ 0.0 & \text{otherwise} \end{cases}$$
- Given seat $i$'s recorded state sequence $s_0, s_1, \dots, s_{T_i - 1}$ in
  that game, compute `target_model` predictions
  $v_t = V_{\theta_{\text{target}}}(s_t) \in (0, 1)$ (with `torch.no_grad()`)
  and recurse backward from the end of the game:
  $$G_{T_i}^{\lambda} = z_i, \qquad G_t^{\lambda} = (1 - \lambda)\,v_{t+1} + \lambda\,G_{t+1}^{\lambda} \quad (\text{with } v_{T_i} = z_i,\; G_{T_i - 1}^{\lambda} = z_i)$$
  - Note: $\lambda = 1.0$ recovers pure AlphaZero-style Monte Carlo terminal
    outcomes (`z_i`); default `td_lambda = 0.8` blends future value forecasts
    with `z_i` to filter out multi-round card-draw luck.
- **Loss**: Binary cross-entropy with logits
  (`F.binary_cross_entropy_with_logits(logits, targets)`), minimized over the
  rollout batch.

### 4. Checkpointing, validation tournament, and CLI

Mirror the structure and statistical discipline of `bots/training/decision.py`:

- `TrainingOptions` frozen dataclass + `train(options) -> dict[str, tuple[float, ...]]`
  + `main(argv)` CLI entry point.
- CLI flags:
  - `--checkpoint` (default `Path('reinforcement-checkpoint.pt')`, resumable,
    git-ignored, storing RNG states, optimizer state, archive, and protocol
    metadata so incompatible settings raise `TrainingConfigurationError`),
  - `--output` (optional `.toml` path to write a `BotSpec` directly, while also
    printing `[params]` to stdout),
  - `--updates`, `--games-per-update`, `--td-lambda`, `--lr`,
  - `--validation-games` (default `10000`),
  - `--random-state` (default `42`) and `--validation-random-state` (default
    `43`, required to differ from `--random-state`),
  - `--jobs` (for parallel tournament validation), `--quiet`.
- **Validation gate**:
  - Save top periodic checkpoints during training (scored on quick validation
    mini-batches) plus the final EMA model.
  - Run a held-out tournament on `validation_random_state` pitting candidate
    checkpoints directly against **`decision`** (the current strongest preset)
    and the standard lineup (`threshold-20`, `threshold-30`, `expected`), plus
    a multi-size check across `2..10` players.
  - Report paired split-tie win-rate differences (`paired_win_rate_difference`)
    and `TournamentResult.differences` rating intervals vs. `decision`.

---

## Implementation order

1. **Dependencies & `.gitignore`**
   - Add `torch` to `[dependency-groups] training` in `pyproject.toml` and run
     `uv lock`.
   - Add `*.pt` (or `reinforcement-checkpoint.pt`) to `.gitignore`.
2. **Feature extraction & value lookahead (`src/flip_seven_bots/bots/reinforcement.py`)**
   - Implement `extract_features(view, seat) -> tuple[float, ...]` (`len == 15`),
     `evaluate_state(view, seat, weights) -> float`, move-scoring lookahead for
     `HitOrStay` and `ChooseTarget`, and `ReinforcementBot`.
   - Register `'reinforcement'` in `bots/kinds.py`, export `ReinforcementBot`
     in `bots/__init__.py`, add an initial `presets/reinforcement.toml`, and
     add `'reinforcement'` to `PRESETS` in `bots/library.py`.
3. **Bot & feature unit tests (`tests/test_bots.py`, `tests/test_reinforcement.py`)**
   - Verify parameter validation, serialization round-trip via `BotSpec`,
     deterministic conformance across `base`/`vengeance`/`brutal` for `2` and
     `10` players, exact terminal value (`1/k` and `0`), round-boundary
     continuity (`in_round`), `over_target_status` cliff behavior, and
     threat-weighted `Freeze` / `Second Chance` targeting.
4. **RL trainer (`bots/training/reinforcement.py`) & trainer tests (`tests/test_reinforcement_training.py`)**
   - Implement `HierarchicalValueModel`, `TD(λ)` return calculation, fast
     self-play + league rollout collector, checkpoint save/resume with protocol
     checks, and held-out validation tournament reporting.
   - Test `TD(λ)` boundary cases ($\lambda = 0$ and $\lambda = 1$), checkpoint
     resumption, invalid option handling, and end-to-end smoke training.
5. **Train and validate `presets/reinforcement.toml`**
   - Run full training and held-out validation against `decision.toml` across
     4-player default tournaments and 2–10 player tables; commit the validated
     `src/flip_seven_bots/bots/presets/reinforcement.toml`.
6. **Documentation updates**
   - Document `ReinforcementBot` and `bots/training/reinforcement.py` in
     [writing-bots.md](./writing-bots.md) and [reference.md](./reference.md),
     then remove this plan file.

## Tests

- **Conformance (`tests/test_bots.py`)**: Adding `'reinforcement'` to `PRESETS`
  automatically runs `test_preset_bots_play_legal_reproducible_games` across
  `base`, `vengeance`, and `brutal` at both `MIN_PLAYERS_PER_GAME` (2) and
  `MAX_PLAYERS_PER_GAME` (10).
- **Feature & policy invariants (`tests/test_reinforcement.py`)**:
  - Rejects wrong tuple lengths (`!= 15`), `nan`, and `inf` in any `weights_n`.
  - Terminal `GameView` ignores weights and returns `1.0` for sole winner,
    `0.5` for a 2-way tie, and `0.0` for losers.
  - All 15 features stay finite on extreme Brutal negative scores, empty draw
    piles triggering discard reshuffle, and round boundaries.
  - With positive `over_target_status` weight, a bot trailing a stayed 205
    opponent at 198 hits despite high bust risk, and stays at 205 when leading
    all stayed opponents.
  - With negative `opp_active_continuation` weight, `Freeze` prefers freezing
    an active leader holding `[2]` over a far-trailing opponent holding `[2]`;
    with negative `opp_second_chance` weight, a spare `Second Chance` goes to
    the far-trailing opponent rather than the race leader.
  - With negative `my_unbanked_exposure` weight, `Freeze` freezes `seat` itself
    when holding a large unbanked game-winning lead with active opponents still
    to act.
- **Trainer (`tests/test_reinforcement_training.py`)**:
  - `pytest.importorskip('torch')` (matching `pytest.importorskip('optuna')` in
    `tests/test_decision_training.py` so default `uv run pytest` passes with or
    without the `training` group installed).
  - Exact check of `td_lambda_returns` for $\lambda = 1.0$ (equals terminal
    win share everywhere) and $\lambda = 0.0$ (one-step bootstrap).
  - Smoke run (`--updates 2 --games-per-update 4 --validation-games 6 --quiet`)
    saves a checkpoint, resumes cleanly to `--updates 4`, rejects mismatched
    protocol settings, and produces valid 15-float `weights_2..weights_10`
    accepted by `ReinforcementBot`.

## Acceptance checks

```shell
uv run pytest
uv run --group training pytest
uv run ruff check
uv run ruff format --check
uv run pyright

uv run --group training python bots/training/reinforcement.py --jobs 4
uv run flip7 compare reinforcement decision --games 5000 --random-state 100 --jobs 4
uv run flip7 tournament --bot threshold-20 --bot threshold-30 --bot expected \
    --bot decision --bot reinforcement --games 5000 --random-state 101 --jobs 4
```

Verify that `reinforcement` achieves a statistically significant positive
rating and split-tie win-rate advantage over `decision` on held-out seeds, and
remains competitive across 2-player, 4-player, and large-table (`6..10` player)
tournaments.

## Open questions

Each has a concrete default above so implementation can proceed directly:

1. **Default tournament lineup (`DEFAULT_BOTS` in `tournament/cli.py`).**
   Default: keep `DEFAULT_BOTS` unchanged initially (`threshold-20`,
   `threshold-30`, `expected`, `decision`) or add/swap `reinforcement` once its
   trained preset is validated.
2. **Parallel rollout collection during training.** Default: run game rollouts
   in-process first (since pure-Python `Game` stepping without DataFrame/copy
   overhead runs ~1,000+ games/sec on one core and avoids IPC overhead per
   gradient step), adding multiprocessing rollout workers only if profiling
   shows rollout collection dominates runtime.
3. **Optional warm-start vs. zero initialization.** Default: zero-initialize
   `delta` and initialize `shared` near zero (with high initial exploration
   temperature $\tau$), so the bot discovers weights purely via RL without
   inheriting `DecisionBot`'s biases.

## Deferred work

- **Multi-layer neural value network (`np.ndarray` / `.npz` preset)**: Reuse
  `bots/training/reinforcement.py` with a richer feature vector and small MLP
  (`nn.Sequential`), exporting NumPy weight matrices via `BotSpec`'s `.npz`
  support to capture higher-order feature interactions automatically.
- **Learned Vengeance & Brutal Mode heads**: Extend state features and
  `ChooseCard` / `FlipSevenBonus` lookahead to train specialized weights for
  `VengeanceRules(brutal=False)` and `VengeanceRules(brutal=True)`.
- **Deeper within-round search**: 2-ply lookahead or rollout-backed leaf
  evaluation in late-game critical turns (`>= 180` points).
