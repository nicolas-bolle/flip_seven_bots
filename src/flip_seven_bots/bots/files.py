"""Save bots to files and load them back.

A bot file is TOML naming a registered kind and its parameters. Array
parameters are stored in an NPZ file beside it::

    kind = "threshold"        # required: a registered kind
    name = "Threshold 30"     # optional display name; defaults to the file stem
    commit = "1baff78"        # written by save_bot; ignored on load
    arrays = "champion.npz"   # only with array parameters; relative to this file

    [params]                  # one key per parameter
    threshold = 30
"""

import hashlib
import io
import tomllib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tomli_w

from flip_seven_bots.provenance import git_commit

from . import kinds
from .base import Bot, fresh, parameter_values

_KEYS = {'kind', 'name', 'commit', 'arrays', 'params'}


@dataclass(frozen=True)
class LoadedBot:
    """A bot loaded from a file; call it with a random state for a fresh bot per game."""

    source: str
    """The name or path the bot was requested by."""

    name: str
    """Display name."""

    bot: Bot
    """Prototype holding the parameters; never played directly."""

    sha256: str
    """Hash of the TOML bytes followed by the NPZ bytes, if any."""

    def __call__(self, random_state: int | None) -> Bot:
        return fresh(self.bot, random_state)


def load_bot(path: str | Path) -> LoadedBot:
    """Load a bot file, checking every parameter against the bot's declaration.

    Raises ``ValueError`` starting with the path for any problem, including a
    missing file or parameter values the bot itself rejects.
    """
    path = Path(path)
    try:
        return _load(path)
    except ValueError as error:
        raise ValueError(f'{path}: {error}') from error


def _load(path: Path) -> LoadedBot:
    try:
        toml_bytes = path.read_bytes()
    except OSError as error:
        raise ValueError(f'cannot read bot file ({error.strerror})') from error
    try:
        data = tomllib.loads(toml_bytes.decode())
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as error:
        raise ValueError(f'invalid TOML: {error}') from error
    if unknown := set(data) - _KEYS:
        raise ValueError(f'unknown keys: {", ".join(sorted(unknown))}')
    for key in _KEYS - {'params'}:
        if key in data and not isinstance(data[key], str):
            raise ValueError(f'{key} must be a string')
    if 'kind' not in data:
        raise ValueError('missing kind')
    try:
        bot_type = kinds.bot_type(data['kind'])
    except KeyError:
        raise ValueError(
            f'unknown kind {data["kind"]!r}; choose from {", ".join(kinds.kinds())}'
        ) from None
    params = data.get('params', {})
    if not isinstance(params, dict):
        raise ValueError('params must be a table')  # noqa: TRY004 - bad file content

    declared = kinds.parameters(bot_type)
    array_names = {name for name, hint in declared.items() if kinds.is_array_type(hint)}
    expected = declared.keys() - array_names
    if missing := expected - params.keys():
        raise ValueError(f'missing parameters: {", ".join(sorted(missing))}')
    if unknown := params.keys() - expected:
        raise ValueError(f'unknown parameters: {", ".join(sorted(unknown))}')
    values = {name: _from_toml(name, declared[name], params[name]) for name in params}

    npz_bytes = b''
    if array_names or 'arrays' in data:
        if 'arrays' not in data:
            raise ValueError(
                f'missing arrays file for {", ".join(sorted(array_names))}'
            )
        npz_path = path.parent / data['arrays']
        try:
            npz_bytes = npz_path.read_bytes()
        except OSError as error:
            raise ValueError(
                f'cannot read arrays file {npz_path} ({error.strerror})'
            ) from error
        values |= _load_arrays(npz_bytes, array_names)

    try:
        bot = bot_type(**values)
    except (TypeError, ValueError) as error:
        raise ValueError(f'invalid parameters: {error}') from error
    return LoadedBot(
        source=str(path),
        name=data.get('name', path.stem),
        bot=bot,
        sha256=hashlib.sha256(toml_bytes + npz_bytes).hexdigest(),
    )


def _load_arrays(npz_bytes: bytes, names: set[str]) -> dict[str, np.ndarray]:
    try:
        with np.load(io.BytesIO(npz_bytes), allow_pickle=False) as npz:
            found = set(npz.files)
            if missing := names - found:
                raise ValueError(f'missing arrays: {", ".join(sorted(missing))}')
            if unknown := found - names:
                raise ValueError(f'unknown arrays: {", ".join(sorted(unknown))}')
            return {name: npz[name] for name in names}
    except (OSError, EOFError) as error:
        raise ValueError(f'invalid arrays file: {error}') from error


def _from_toml(name: str, hint: object, value: object) -> object:
    item_type = kinds.tuple_item_type(hint)
    if item_type is not None:
        if not isinstance(value, list):
            raise ValueError(f'parameter {name!r} must be an array')
        return tuple(_scalar(name, item_type, item) for item in value)
    assert isinstance(hint, type)
    return _scalar(name, hint, value)


def _scalar(name: str, expected: type, value: object) -> object:
    # bool is a subclass of int, so it is never accepted for numbers.
    if expected is float and type(value) is int:
        return float(value)
    if type(value) is not expected:
        raise ValueError(
            f'parameter {name!r} must be {expected.__name__}, '
            f'not {type(value).__name__}'
        )
    return value


def save_bot(bot: Bot, path: str | Path, *, name: str | None = None) -> None:
    """Write ``bot``'s parameters to a TOML file at ``path``.

    Array parameters go to ``path`` with an ``.npz`` suffix. The file records
    the git commit and, if given, a display name. Raises ``ValueError`` if
    ``bot``'s class is not registered.
    """
    path = Path(path)
    kind = kinds.kind_of(type(bot))
    if kind is None:
        raise ValueError(
            f'{type(bot).__name__} is not a registered bot kind; register it first'
        )
    data: dict[str, object] = {'kind': kind}
    if name is not None:
        data['name'] = name
    data['commit'] = git_commit()
    params: dict[str, object] = {}
    arrays: dict[str, np.ndarray] = {}
    values = parameter_values(bot)
    for field, hint in kinds.parameters(type(bot)).items():
        value = values[field]
        if kinds.is_array_type(hint):
            arrays[field] = np.asarray(value)
        elif kinds.tuple_item_type(hint) is not None:
            if not isinstance(value, tuple):
                raise ValueError(f'parameter {field!r} must be a tuple')
            params[field] = [_to_toml(item) for item in value]
        else:
            params[field] = _to_toml(value)
    npz_path = path.with_suffix('.npz')
    if arrays:
        data['arrays'] = npz_path.name
    if params:
        data['params'] = params
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(tomli_w.dumps(data))
    if arrays:
        with npz_path.open('wb') as file:
            np.savez(file, allow_pickle=False, **arrays)


def _to_toml(value: object) -> object:
    return value.item() if isinstance(value, np.generic) else value
