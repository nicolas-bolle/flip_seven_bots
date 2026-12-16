"""Find bots by name among the bundled presets and the user's ``bots/`` folder."""

from collections import Counter
from collections.abc import Sequence
from dataclasses import replace
from importlib.resources import as_file, files
from importlib.resources.abc import Traversable
from pathlib import Path

from .files import BotSpec

PRESETS = (
    'random',
    'threshold-20',
    'threshold-30',
    'threshold-40',
    'expected',
    'ev-bonus',
    'decision',
    'reinforcement',
)
"""Bundled bot names, in listing order; each has a file in ``bots/presets``."""

USER_DIR = Path('bots')
"""Folder of user bot files, relative to the working directory."""


def _presets() -> dict[str, Traversable]:
    folder = files('flip_seven_bots.bots') / 'presets'
    return {name: folder / f'{name}.toml' for name in PRESETS}


def _user_bots() -> dict[str, Path]:
    if not USER_DIR.is_dir():
        return {}
    return {path.stem: path for path in sorted(USER_DIR.glob('*.toml'))}


def _library() -> dict[str, Traversable | Path]:
    presets = _presets()
    user = _user_bots()
    for name in sorted(presets.keys() & user.keys()):
        raise ValueError(
            f'bot name {name!r} is used by both the preset {presets[name]} '
            f'and {user[name]}; rename {user[name]}'
        )
    return {**presets, **user}


def available() -> tuple[str, ...]:
    """Bot names: the presets, then files in ``bots/`` alphabetically by name."""
    return tuple(_library())


def location(name: str) -> Path | None:
    """The user file for bot ``name``, or ``None`` for a preset.

    Raises ``ValueError`` for an unknown name.
    """
    if name not in _library():
        raise ValueError(f'unknown bot {name!r}')
    return _user_bots().get(name)


def resolve(text: str) -> BotSpec:
    """Load a bot from ``[NAME=]BOT``, where BOT is a bot name or a ``.toml`` path.

    NAME, if given, replaces the file's display name. Raises ``ValueError`` with
    a user-facing message for an unknown name or an invalid file.
    """
    display, separator, source = text.partition('=')
    if not separator:
        display, source = '', display
    display, source = display.strip(), source.strip()
    if separator and not display:
        raise ValueError('a bot name must not be blank')
    if source.endswith('.toml'):
        loaded = BotSpec.load(source)
    else:
        library = _library()
        if source not in library:
            raise ValueError(
                f'unknown bot {source!r}; choose from {", ".join(library)} '
                'or give a path ending in .toml'
            )
        with as_file(library[source]) as path:
            loaded = BotSpec.load(path)
    return replace(loaded, source=source, name=display or loaded.name)


def number_duplicates(names: Sequence[str]) -> list[str]:
    """Make names unique by numbering repeats in order: ``A, A, B`` becomes ``A 1, A 2, B``."""
    counts = Counter(names)
    seen: Counter[str] = Counter()
    numbered = []
    for name in names:
        if counts[name] > 1:
            seen[name] += 1
            name = f'{name} {seen[name]}'
        numbered.append(name)
    return numbered
