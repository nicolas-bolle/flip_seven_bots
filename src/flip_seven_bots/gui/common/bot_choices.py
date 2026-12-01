"""Bot choices that setup screens cycle through."""

from collections.abc import Iterable, Sequence
from pathlib import PurePath

from flip_seven_bots.bots.library import available


def bot_choices(sources: Iterable[str]) -> tuple[tuple[str, ...], str | None]:
    """Available bot names followed by any other ``sources``, and any lookup error.

    ``sources`` are the bots already on the screen, so a bot given by path at
    launch stays selectable. If the names cannot be listed, only ``sources``
    are returned, with the error message.
    """
    try:
        names, error = available(), None
    except ValueError as exception:
        names, error = (), str(exception)
    extra = [source for source in dict.fromkeys(sources) if source not in names]
    return (*names, *extra), error


def next_choice[T](choices: Sequence[T], current: T) -> T:
    """The choice after ``current``, wrapping around; the first if ``current`` is absent."""
    if current not in choices:
        return choices[0]
    return choices[(choices.index(current) + 1) % len(choices)]


def bot_label(source: str) -> str:
    """Button text for a bot: its name, or the file name of a path."""
    return PurePath(source).name if source.endswith('.toml') else source
