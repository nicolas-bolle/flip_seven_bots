"""Interactive tournament setup."""

from dataclasses import dataclass, replace

import pygame

from flip_seven_bots.bots.files import BotSpec
from flip_seven_bots.bots.library import number_duplicates, resolve
from flip_seven_bots.game import MIN_PLAYERS_PER_GAME
from flip_seven_bots.tournament.config import TournamentOptions
from flip_seven_bots.tournament.core import max_table_size

from ..common.bot_choices import bot_choices, bot_label, next_choice
from ..common.theme import ACCENT, BACKGROUND, MUTED
from ..common.widgets import draw_button, draw_field, draw_text

BASE_BUTTON = pygame.Rect(90, 135, 260, 52)
VENGEANCE_BUTTON = pygame.Rect(365, 135, 330, 52)
BRUTAL_BUTTON = pygame.Rect(710, 135, 270, 52)
GAMES_FIELD = pygame.Rect(90, 243, 180, 48)
TABLE_FIELD = pygame.Rect(300, 243, 180, 48)
RANDOM_STATE_FIELD = pygame.Rect(510, 243, 180, 48)
JOBS_FIELD = pygame.Rect(720, 243, 180, 48)
ADD_BUTTON = pygame.Rect(90, 800, 220, 48)
START_BUTTON = pygame.Rect(1000, 795, 190, 56)
MAX_BOTS = 10
MAX_NAME_LENGTH = 24
MAX_NUMBER_LENGTH = 6
NEW_BOT = 'threshold-30'


@dataclass
class _BotSetting:
    name: str
    source: str
    """Bot name or path."""


def _initial_bot(name: str, bot: object) -> _BotSetting:
    if not isinstance(bot, BotSpec) or bot.source is None:
        raise TypeError(f'bot {name!r} must be loaded by name or path for setup')
    return _BotSetting(name, bot.source)


def _row_rects(index: int) -> tuple[pygame.Rect, pygame.Rect, pygame.Rect]:
    y = 364 + index * 42
    return (
        pygame.Rect(90, y, 320, 38),
        pygame.Rect(425, y, 445, 38),
        pygame.Rect(885, y, 150, 38),
    )


class TournamentSetupScene:
    """Edit the bots and settings of a tournament, starting from ``defaults``.

    ``result`` remains ``None`` until Start validates the settings; invalid
    input instead sets ``error`` for display. Settings without a field here,
    such as the Elo K-factor, are kept from ``defaults``.
    """

    def __init__(self, defaults: TournamentOptions) -> None:
        self._defaults = defaults
        self.bots = [_initial_bot(name, bot) for name, bot in defaults.bots.items()]
        self.vengeance = defaults.vengeance
        self.brutal = defaults.brutal
        self.numbers = {
            'games': str(defaults.games),
            'table': ''
            if defaults.players_per_game is None
            else str(defaults.players_per_game),
            'random_state': ''
            if defaults.random_state is None
            else str(defaults.random_state),
            'jobs': str(defaults.jobs),
        }
        self.result: TournamentOptions | None = None
        self._choices, self.error = bot_choices(
            [NEW_BOT, *(b.source for b in self.bots)]
        )
        self._focus: tuple[str, int] | None = None
        self._title_font = pygame.font.Font(None, 52)
        self._heading_font = pygame.font.Font(None, 32)
        self._font = pygame.font.Font(None, 26)
        self._small_font = pygame.font.Font(None, 21)

    @property
    def dialog_open(self) -> bool:
        """Setup has no modal dialog, so Escape may quit the application."""
        return False

    def handle_event(self, event: pygame.event.Event) -> None:
        """Apply input to the selected field, settings, or Start action."""
        if event.type == pygame.TEXTINPUT and self._focus is not None:
            self._set_focused(self._focused_value() + event.text)
        elif event.type == pygame.KEYDOWN:
            if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                self._start()
            elif self._focus is None:
                return
            elif (
                event.key == pygame.K_a and getattr(event, 'mod', 0) & pygame.KMOD_CTRL
            ):
                self._set_focused('')
            elif event.key == pygame.K_BACKSPACE:
                self._set_focused(self._focused_value()[:-1])
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            self._click(event.pos)

    def _focused_value(self) -> str:
        assert self._focus is not None
        field, index = self._focus
        if field in self.numbers:
            return self.numbers[field]
        return self.bots[index].name

    def _set_focused(self, value: str) -> None:
        assert self._focus is not None
        field, index = self._focus
        if field == 'name':
            self.bots[index].name = value[:MAX_NAME_LENGTH]
        elif field in self.numbers:
            digits = ''.join(char for char in value if char.isdigit())[
                :MAX_NUMBER_LENGTH
            ]
            sign = '-' if field == 'jobs' and value.startswith('-') else ''
            self.numbers[field] = sign + digits
        self.error = None

    def _click(self, pos: tuple[int, int]) -> None:
        self._focus = None
        self.error = None
        fields = {
            'games': GAMES_FIELD,
            'table': TABLE_FIELD,
            'random_state': RANDOM_STATE_FIELD,
            'jobs': JOBS_FIELD,
        }
        clicked = next(
            (name for name, rect in fields.items() if rect.collidepoint(pos)), None
        )
        if clicked is not None:
            self._focus = (clicked, 0)
        elif BASE_BUTTON.collidepoint(pos):
            self.vengeance = self.brutal = False
        elif VENGEANCE_BUTTON.collidepoint(pos):
            self.vengeance = True
        elif BRUTAL_BUTTON.collidepoint(pos) and self.vengeance:
            self.brutal = not self.brutal
        elif ADD_BUTTON.collidepoint(pos) and len(self.bots) < MAX_BOTS:
            self.bots.append(_BotSetting('Threshold 30', NEW_BOT))
        elif START_BUTTON.collidepoint(pos):
            self._start()
        else:
            for index, bot in enumerate(self.bots):
                name, choice, remove = _row_rects(index)
                if name.collidepoint(pos):
                    self._focus = ('name', index)
                elif choice.collidepoint(pos):
                    bot.source = next_choice(self._choices, bot.source)
                elif remove.collidepoint(pos) and len(self.bots) > MIN_PLAYERS_PER_GAME:
                    self.bots.pop(index)
                else:
                    continue
                break

    def _start(self) -> None:
        try:
            self.result = self._validate()
        except ValueError as error:
            self.error = str(error)

    def _validate(self) -> TournamentOptions:
        if any(not bot.name.strip() for bot in self.bots):
            raise ValueError('every bot needs a name')
        names = number_duplicates([bot.name.strip() for bot in self.bots])
        bots = {
            name: resolve(setting.source) for name, setting in zip(names, self.bots)
        }
        games = int(self.numbers['games'] or 0)
        if games < 1:
            raise ValueError('play at least one game')
        table = int(self.numbers['table']) if self.numbers['table'] else None
        largest = max_table_size(len(bots))
        if table is not None and not MIN_PLAYERS_PER_GAME <= table <= largest:
            raise ValueError(
                f'players per game must be between {MIN_PLAYERS_PER_GAME} and {largest}'
            )
        jobs_text = self.numbers['jobs']
        jobs = int(jobs_text) if jobs_text not in ('', '-') else 0
        if jobs != -1 and jobs < 1:
            raise ValueError('use -1 or at least one worker')
        return replace(
            self._defaults,
            bots=bots,
            games=games,
            players_per_game=table,
            random_state=int(self.numbers['random_state'])
            if self.numbers['random_state']
            else None,
            vengeance=self.vengeance,
            brutal=self.vengeance and self.brutal,
            jobs=jobs,
        )

    def update(self, _now: int) -> None:
        """Satisfy the scene interface; setup has no time-dependent updates."""

    def render(
        self, screen: pygame.Surface, _mouse_pos: tuple[int, int] | None = None
    ) -> None:
        """Draw the current settings and any validation error."""
        font, small = self._font, self._small_font
        screen.fill(BACKGROUND)
        draw_text(screen, self._title_font, 'TOURNAMENT SETUP', (90, 45), ACCENT)
        draw_text(screen, self._heading_font, 'Game mode', (90, 95))
        draw_button(screen, font, BASE_BUTTON, 'Flip 7', not self.vengeance)
        draw_button(screen, font, VENGEANCE_BUTTON, 'With a Vengeance', self.vengeance)
        draw_button(
            screen,
            font,
            BRUTAL_BUTTON,
            f'Brutal: {"on" if self.brutal else "off"}',
            self.brutal,
            disabled=not self.vengeance,
        )
        labels = (
            ('games', GAMES_FIELD, 'GAMES'),
            ('table', TABLE_FIELD, 'PER GAME (BLANK = ALL)'),
            ('random_state', RANDOM_STATE_FIELD, 'RANDOM STATE'),
            ('jobs', JOBS_FIELD, 'WORKERS (-1 = ALL)'),
        )
        for field, rect, label in labels:
            draw_text(screen, small, label, (rect.x, rect.y - 23), MUTED)
            draw_field(
                screen, font, rect, self.numbers[field], self._focus == (field, 0)
            )

        draw_text(screen, self._heading_font, 'Bots', (90, 310))
        draw_text(screen, small, 'NAME', (90, 342), MUTED)
        draw_text(screen, small, 'BOT (CLICK TO CHANGE)', (425, 342), MUTED)
        for index, bot in enumerate(self.bots):
            name, choice, remove = _row_rects(index)
            draw_field(screen, font, name, bot.name, self._focus == ('name', index))
            draw_button(screen, font, choice, bot_label(bot.source))
            draw_button(
                screen,
                font,
                remove,
                'Remove',
                disabled=len(self.bots) <= MIN_PLAYERS_PER_GAME,
            )
        draw_button(
            screen, font, ADD_BUTTON, 'Add bot', disabled=len(self.bots) >= MAX_BOTS
        )
        draw_button(screen, font, START_BUTTON, 'Start  [Enter]', selected=True)
        draw_text(
            screen,
            small,
            'Click a field to edit; Ctrl+A clears it. Esc quits.',
            (340, 816),
            MUTED,
        )
        if self.error is not None:
            draw_text(screen, font, self.error, (90, 862), ACCENT)
