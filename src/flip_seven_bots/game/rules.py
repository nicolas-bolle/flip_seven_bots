"""The rules of the base game and With a Vengeance: every card effect and score.

Rules objects hold settings only. They change a ``GameState`` solely through
its journaled primitives, so every change can be undone. A step takes one
input, either a seat's move or the card just drawn, applies it, and runs
automatic effects until the state is waiting again.
"""

from collections.abc import Iterable
from dataclasses import dataclass

from .model import (
    Card,
    CardDrawn,
    CardType,
    ChooseCard,
    ChooseTarget,
    Decision,
    DiscardShuffled,
    FlipSevenBonus,
    HitOrStay,
    Move,
    MoveChosen,
    PickCard,
    PlayerStatus,
    RoundEnded,
    RoundResult,
    RoundStarted,
    Stay,
    Target,
)
from .state import (
    DrawCard,
    EndRound,
    FindTurn,
    FinishFlip,
    GameState,
    Player,
    Resolve,
)

TARGET_SCORE = 200
FLIP_SEVEN_BONUS = 15

MIN_PLAYERS_PER_GAME = 2
"""Fewest seats a game allows."""

MAX_PLAYERS_PER_GAME = 10
"""Most seats a game allows, so the draw and discard piles can never both run out.

Each player holds at most seven number cards, and the one drawing at most six,
so with more seats every number card could be on the table with none to draw.
"""

_SECOND_CHANCE = Card(CardType.SECOND_CHANCE)
_VENGEANCE_ACTIONS = frozenset(
    (
        CardType.JUST_ONE_MORE,
        CardType.FLIP_FOUR,
        CardType.SWAP,
        CardType.STEAL,
        CardType.DISCARD,
    )
)
_VENGEANCE_MODIFIERS = frozenset((CardType.SUBTRACT, CardType.DIVIDE))
_ROUND_ACTIONS = frozenset((CardType.FREEZE, CardType.FLIP_THREE))
_SINGLE_USE = _VENGEANCE_ACTIONS | _ROUND_ACTIONS
_REVEALED = _SINGLE_USE | _VENGEANCE_MODIFIERS
"""Cards that wait in the unresolved area for a target or card choice."""
_PICK_CARD = frozenset((CardType.SWAP, CardType.STEAL, CardType.DISCARD))


def _score_base(cards: Iterable[Card]) -> int:
    number_total = 0
    multiplier = 1
    modifiers = 0
    for card in cards:
        kind = card.kind
        if kind is CardType.NUMBER:
            number_total += card.value
        elif kind is CardType.ADD:
            modifiers += card.value
        elif kind is CardType.MULTIPLY:
            multiplier = 2
    return number_total * multiplier + modifiers


def _score_vengeance(cards: Iterable[Card], brutal: bool) -> int:
    cards = tuple(cards)
    if any(card.kind is CardType.ZERO for card in cards):
        return 0
    total = sum(card.value for card in cards if card.is_number)
    if any(card.kind is CardType.DIVIDE for card in cards):
        total //= 2
    total -= sum(card.value for card in cards if card.kind is CardType.SUBTRACT)
    return total if brutal else max(0, total)


@dataclass(frozen=True)
class Rules:
    """The base game.

    ``target_score`` ends the match after a round in which someone reaches
    it, and ``flip_seven_bonus`` is awarded for seven number cards.
    Variants override methods.
    """

    target_score: int = TARGET_SCORE
    flip_seven_bonus: int = FLIP_SEVEN_BONUS

    def build_deck(self) -> list[Card]:
        """Build the unshuffled deck, including duplicate cards."""
        cards = [Card(CardType.NUMBER, 0)]
        cards.extend(
            Card(CardType.NUMBER, number)
            for number in range(1, 13)
            for _ in range(number)
        )
        cards.extend(Card(CardType.ADD, value) for value in (2, 4, 6, 8, 10))
        cards.append(Card(CardType.MULTIPLY, 2))
        for kind in (CardType.FREEZE, CardType.FLIP_THREE, CardType.SECOND_CHANCE):
            cards.extend(Card(kind) for _ in range(3))
        return cards

    def score_cards(self, player: Player, *, flip_seven: bool = False) -> int:
        """Score ``player``'s hand, excluding any Flip 7 bonus or penalty.

        A busted hand scores zero. ``flip_seven`` says the hand achieved
        Flip 7, which some variants score differently.
        """
        return 0 if player.is_busted else _score_base(player.cards)

    def new_state(
        self,
        player_count: int,
        *,
        dealer: int = 0,
        draw_pile: Iterable[Card] | None = None,
    ) -> GameState:
        """Start a match and run it until it needs a card or a decision.

        ``draw_pile`` defaults to ``build_deck()``.
        """
        if not MIN_PLAYERS_PER_GAME <= player_count <= MAX_PLAYERS_PER_GAME:
            raise ValueError(
                f'player_count must be between {MIN_PLAYERS_PER_GAME} and '
                f'{MAX_PLAYERS_PER_GAME}'
            )
        if not 0 <= dealer < player_count:
            raise ValueError('dealer must be a valid player index')
        state = GameState(
            player_count,
            dealer,
            self.build_deck() if draw_pile is None else draw_pile,
        )
        self._start_round(state)
        self._advance(state)
        return state

    def legal_moves(self, state: GameState) -> tuple[Move, ...]:
        """Moves the pending decision allows; empty while waiting for a card."""
        decision = state.decision
        return () if decision is None else decision.moves

    def step(self, state: GameState, given: Move | Card) -> None:
        """Apply a move or a drawn card, then run effects until the state waits again.

        Raises ``ValueError`` if the game is over, the move is illegal, or the
        card is not available to draw, and ``TypeError`` for a move when a card
        is needed. A card must be
        in the draw pile, or in the discard pile when the draw pile is empty
        (which reshuffles the discard pile into it).
        """
        waiting = state.waiting
        if waiting is None:
            raise ValueError('the game is over')
        if isinstance(waiting, DrawCard):
            if not isinstance(given, Card):
                raise TypeError(f'expected a card for seat {waiting.player}')
            reshuffle = not state.draw_count
            if not (
                given in state.discard if reshuffle else state.draw_pile.get(given)
            ):
                raise ValueError(f'{given!r} is not available to draw')
            if reshuffle:
                state.log(DiscardShuffled(state.round_number))
                state.reshuffle()
            state.log(CardDrawn(state.round_number, waiting.player, given))
            state.set_waiting(None)
            state.take(given)
            self._receive(state, waiting, given)
        else:
            if given not in waiting.moves:
                raise ValueError(f'illegal move: {given!r}')
            assert not isinstance(given, Card)
            state.log(MoveChosen(state.round_number, waiting.player, given))
            state.set_waiting(None)
            self._apply_move(state, waiting, given)
        self._advance(state)

    # Variant hooks.

    def _round_over(self, state: GameState) -> bool:
        """Whether the round ends now, even with effects still queued."""
        return not any(player.is_active for player in state.players)

    def _can_target(self, player: Player, card: Card) -> bool:
        """Whether ``player`` may receive ``card`` through a ``ChooseTarget``."""
        return player.is_active

    def _flip_seven_decision(self, state: GameState, seat: int) -> Decision | None:
        """A decision owed by the Flip 7 player before scoring, if any."""
        return None

    # The step machinery.

    def _advance(self, state: GameState) -> None:
        """Run queued automatic effects until a card or decision is needed, or the game ends."""
        players = state.players
        while state.waiting is None and not state.winners:
            if self._round_over(state):
                self._end_round(state, None)
                continue
            match state.pop_task():
                case DrawCard(player=seat, force=force) as task:
                    player = players[seat]
                    if player.is_active or (force and not player.is_busted):
                        state.set_waiting(task)
                case Resolve(player=seat, card=card, flipper=flipper):
                    if flipper is None or not players[flipper].is_busted:
                        self._resolve(state, seat, card)
                    elif card.kind not in _ROUND_ACTIONS:
                        self._discard_unresolved(state, seat, card)
                case FinishFlip(player=seat, card=card, deferred=deferred):
                    if card.kind not in _ROUND_ACTIONS:
                        self._discard_from_hand(state, seat, card)
                    if not players[seat].is_busted:
                        if deferred:
                            state.push_tasks(
                                *(Resolve(seat, effect, seat) for effect in deferred)
                            )
                    else:
                        for effect in deferred:
                            if effect.kind not in _ROUND_ACTIONS:
                                self._discard_unresolved(state, seat, effect)
                case FindTurn(start=start):
                    if any(player.is_active for player in players):
                        self._find_turn(state, start)
                    else:
                        self._end_round(state, None)
                case EndRound(flip_seven_player=flip_seven_player):
                    self._end_round(state, flip_seven_player)

    def _apply_move(self, state: GameState, decision: Decision, move: Move) -> None:
        match decision:
            case ChooseTarget():
                assert isinstance(move, Target)
                self._apply_target(state, decision, move.seat)
            case ChooseCard():
                assert isinstance(move, PickCard)
                self._apply_card_choice(state, decision, move.owner, move.index)
            case FlipSevenBonus(player=seat):
                penalty = move.seat if isinstance(move, Target) else None
                self._finish_round(state, seat, penalty_target=penalty)
            case HitOrStay(player=seat):
                turn = FindTurn((seat + 1) % len(state.players))
                if isinstance(move, Stay):
                    state.push_tasks(turn)
                    state.set(state.players[seat], 'status', PlayerStatus.STAYED)
                else:
                    state.push_tasks(DrawCard(seat), turn)

    def _start_round(self, state: GameState) -> None:
        state.set(state, 'round_number', state.round_number + 1)
        for player in state.players:
            if player.status is not PlayerStatus.ACTIVE:
                state.set(player, 'status', PlayerStatus.ACTIVE)
            state.clear(player.cards)
            state.clear(player.unresolved)
        state.log(RoundStarted(state.round_number))
        count = len(state.players)
        first = (state.dealer + 1) % count
        state.set(
            state,
            'tasks',
            tuple(DrawCard((first + offset) % count) for offset in range(count))
            + (FindTurn(first),),
        )

    def _find_turn(self, state: GameState, start: int) -> None:
        count = len(state.players)
        for offset in range(count):
            seat = (start + offset) % count
            if state.players[seat].is_active:
                state.set_waiting(HitOrStay(seat, self._can_stay(state, seat)))
                return

    def _can_stay(self, state: GameState, seat: int) -> bool:
        cards = state.players[seat].cards
        return bool(cards) and not any(card.kind is CardType.ZERO for card in cards)

    def _receive(self, state: GameState, draw: DrawCard, card: Card) -> None:
        """Place a card just drawn for ``draw.player``."""
        seat = draw.player
        if card.is_number:
            self._receive_number(state, seat, card)
        elif card.kind is CardType.SECOND_CHANCE:
            self._receive_second_chance(state, seat, card)
        elif card.kind in _REVEALED:
            state.append(state.players[seat].unresolved, card)
            if not draw.flip:
                state.push_tasks(Resolve(seat, card))
                return
            # Cards revealed mid-flip wait for the flip, whose FinishFlip is queued behind its draws.
            index, flip = next(
                (index, task)
                for index, task in enumerate(state.tasks)
                if isinstance(task, FinishFlip)
            )
            assert flip.player == seat
            state.replace_task(
                index, FinishFlip(flip.player, flip.card, flip.deferred + (card,))
            )
        else:
            state.append(state.players[seat].cards, card)

    def _receive_number(self, state: GameState, seat: int, card: Card) -> None:
        player = state.players[seat]
        cards = player.cards
        if card.kind is CardType.UNLUCKY_SEVEN:
            index = 0
            while index < len(cards):
                existing = cards[index]
                if existing.is_number or existing.kind in _VENGEANCE_MODIFIERS:
                    state.pop(cards, index)
                    state.append(state.discard, existing)
                else:
                    index += 1
            state.append(cards, card)
            return
        matching = [
            existing
            for existing in cards
            if existing.is_number and existing.value == card.value
        ]
        lucky_thirteen = (
            card.value == 13
            and len(matching) == 1
            and (
                card.kind is CardType.LUCKY_THIRTEEN
                or matching[0].kind is CardType.LUCKY_THIRTEEN
            )
        )
        if not matching or lucky_thirteen:
            state.append(cards, card)
            if player.number_count() == 7 and not any(
                isinstance(task, EndRound) for task in state.tasks
            ):
                state.push_tasks(EndRound(seat))
        elif _SECOND_CHANCE in cards:
            state.remove(cards, _SECOND_CHANCE)
            state.extend(state.discard, (_SECOND_CHANCE, card))
        else:
            state.append(cards, card)
            state.set(player, 'status', PlayerStatus.BUSTED)

    def _receive_second_chance(self, state: GameState, seat: int, card: Card) -> None:
        player = state.players[seat]
        if card not in player.cards:
            state.append(player.cards, card)
            return
        targets = tuple(
            index
            for index, other in enumerate(state.players)
            if index != seat and other.is_active and card not in other.cards
        )
        if targets:
            state.append(player.unresolved, card)
            state.set_waiting(ChooseTarget(seat, card, targets))
        else:
            state.append(state.discard, card)

    def _receive_transferred(self, state: GameState, seat: int, card: Card) -> None:
        if card.is_number:
            self._receive_number(state, seat, card)
        else:
            state.append(state.players[seat].cards, card)

    def _resolve(self, state: GameState, seat: int, card: Card) -> None:
        if card.kind in _PICK_CARD:
            choices = self._card_choices(state, seat, card)
            if choices:
                state.set_waiting(ChooseCard(seat, card, choices))
            else:
                self._discard_unresolved(state, seat, card)
            return
        targets = tuple(
            index
            for index, player in enumerate(state.players)
            if self._can_target(player, card)
        )
        state.set_waiting(ChooseTarget(seat, card, targets))

    def _apply_target(
        self, state: GameState, decision: ChooseTarget, target: int
    ) -> None:
        card = decision.card
        state.remove(state.players[decision.player].unresolved, card)
        recipient = state.players[target]
        match card.kind:
            case CardType.FREEZE:
                state.set(recipient, 'status', PlayerStatus.STAYED)
                state.append(recipient.cards, card)
            case CardType.FLIP_THREE:
                state.append(recipient.cards, card)
                draws = (DrawCard(target, flip=True),) * 3
                state.push_tasks(*draws, FinishFlip(target, card))
            case CardType.JUST_ONE_MORE:
                state.append(state.discard, card)
                state.set(recipient, 'status', PlayerStatus.STAYED)
                state.push_tasks(DrawCard(target, force=True))
            case CardType.FLIP_FOUR:
                state.append(recipient.cards, card)
                draws = (DrawCard(target, flip=True, force=True),) * 4
                state.push_tasks(*draws, FinishFlip(target, card))
            case _:
                state.append(recipient.cards, card)

    def _card_choices(
        self,
        state: GameState,
        seat: int,
        action_card: Card,
        first: tuple[int, int] | None = None,
    ) -> tuple[tuple[int, int], ...]:
        """Find eligible (owner, hand index) pairs for a card-selection effect."""
        choices = tuple(
            (owner, index)
            for owner, player in enumerate(state.players)
            if not player.is_busted
            for index, card in enumerate(player.cards)
            if (card.is_number or card.kind in _VENGEANCE_MODIFIERS)
            and (action_card.kind is not CardType.STEAL or owner != seat)
            and (first is None or owner != first[0])
        )
        if (
            action_card.kind is CardType.SWAP
            and first is None
            and len({owner for owner, _ in choices}) < 2
        ):
            return ()
        return choices

    def _apply_card_choice(
        self, state: GameState, decision: ChooseCard, owner: int, index: int
    ) -> None:
        kind = decision.card.kind
        if kind is CardType.SWAP and decision.first is None:
            first = (owner, index)
            choices = self._card_choices(state, decision.player, decision.card, first)
            state.set_waiting(
                ChooseCard(decision.player, decision.card, choices, first),
            )
            return
        card = state.pop(state.players[owner].cards, index)
        if kind is CardType.DISCARD:
            state.append(state.discard, card)
        elif kind is CardType.STEAL:
            self._receive_transferred(state, decision.player, card)
        else:
            assert decision.first is not None
            first_owner, first_index = decision.first
            first_card = state.pop(state.players[first_owner].cards, first_index)
            self._receive_transferred(state, first_owner, card)
            self._receive_transferred(state, owner, first_card)
        self._discard_unresolved(state, decision.player, decision.card)

    def _discard_from_hand(self, state: GameState, seat: int, card: Card) -> None:
        state.remove(state.players[seat].cards, card)
        state.append(state.discard, card)

    def _discard_unresolved(self, state: GameState, seat: int, card: Card) -> None:
        state.remove(state.players[seat].unresolved, card)
        state.append(state.discard, card)

    def _end_round(self, state: GameState, flip_seven_player: int | None) -> None:
        if flip_seven_player is not None:
            decision = self._flip_seven_decision(state, flip_seven_player)
            if decision is not None:
                state.set_waiting(decision)
                return
        self._finish_round(state, flip_seven_player)

    def _finish_round(
        self,
        state: GameState,
        flip_seven_player: int | None,
        *,
        penalty_target: int | None = None,
    ) -> None:
        bonus = self.flip_seven_bonus
        players = state.players
        scores = tuple(
            self.score_cards(player, flip_seven=seat == flip_seven_player)
            + (bonus if seat == flip_seven_player and penalty_target is None else 0)
            - (bonus if seat == penalty_target else 0)
            for seat, player in enumerate(players)
        )
        for player in players:
            cards = player.cards
            index = 0
            while index < len(cards):
                card = cards[index]
                if card.kind in _SINGLE_USE:
                    state.pop(cards, index)
                    state.append(state.discard, card)
                else:
                    index += 1
            state.extend(state.discard, player.unresolved)
            state.clear(player.unresolved)
        for player, score in zip(players, scores):
            if score:
                state.set(player, 'total_score', player.total_score + score)
        totals = tuple(player.total_score for player in players)
        result = RoundResult(state.round_number, scores, totals, flip_seven_player)
        state.set(state, 'last_round', result)
        state.log(RoundEnded(state.round_number, result))
        high_score = max(totals)
        if high_score >= self.target_score:
            state.set(
                state,
                'winners',
                tuple(seat for seat, total in enumerate(totals) if total == high_score),
            )
            state.set(state, 'tasks', ())
        else:
            for player in players:
                state.extend(state.discard, player.cards)
            state.set(state, 'dealer', (state.dealer + 1) % len(players))
            self._start_round(state)


@dataclass(frozen=True)
class VengeanceRules(Rules):
    """With a Vengeance, optionally in Brutal Mode.

    Queued effects still run after nobody is active. Brutal Mode allows
    negative scores, permits modifiers on busted players, and lets a Flip 7
    player choose an opponent to receive a bonus penalty.
    """

    brutal: bool = False

    def build_deck(self) -> list[Card]:
        cards = [
            Card(CardType.NUMBER, number)
            for number in range(1, 14)
            for _ in range(number - 1 if number in (7, 13) else number)
        ]
        cards.extend(
            (
                Card(CardType.ZERO, 0),
                Card(CardType.UNLUCKY_SEVEN, 7),
                Card(CardType.LUCKY_THIRTEEN, 13),
            )
        )
        cards.extend(Card(CardType.SUBTRACT, value) for value in (2, 4, 6, 8, 10))
        cards.append(Card(CardType.DIVIDE, 2))
        for kind in (
            CardType.JUST_ONE_MORE,
            CardType.FLIP_FOUR,
            CardType.SWAP,
            CardType.STEAL,
            CardType.DISCARD,
        ):
            cards.extend(Card(kind) for _ in range(2))
        return cards

    def score_cards(self, player: Player, *, flip_seven: bool = False) -> int:
        """Score ``player``'s hand, excluding any Flip 7 bonus or penalty.

        Zero makes the hand worth zero, except in a Flip 7. Otherwise, divide
        the number sum by two when applicable, rounding down, then subtract
        modifiers. Normal mode clamps at zero and scores a bust as zero;
        Brutal Mode permits negative scores and applies a busted hand's
        modifiers.
        """
        if player.is_busted:
            if not self.brutal:
                return 0
            return _score_vengeance(
                (card for card in player.cards if card.kind in _VENGEANCE_MODIFIERS),
                True,
            )
        if flip_seven:
            return _score_vengeance(
                (card for card in player.cards if card.kind is not CardType.ZERO),
                self.brutal,
            )
        return _score_vengeance(player.cards, self.brutal)

    def _round_over(self, state: GameState) -> bool:
        return False

    def _can_target(self, player: Player, card: Card) -> bool:
        return not player.is_busted or (
            self.brutal and card.kind in _VENGEANCE_MODIFIERS
        )

    def _flip_seven_decision(self, state: GameState, seat: int) -> Decision | None:
        if not self.brutal:
            return None
        return FlipSevenBonus(
            seat, tuple(other for other in range(len(state.players)) if other != seat)
        )
