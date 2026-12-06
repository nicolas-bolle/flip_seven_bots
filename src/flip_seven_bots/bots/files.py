"""Bot specs: a bot's kind and parameters, saved as TOML bot files.

A bot file names a registered kind, a display name, and the parameters.
Array parameters are stored in an NPZ file beside it::

    kind = "threshold"        # required: a registered kind
    name = "Threshold 30"     # required: display name
    commit = "1baff78"        # written when saving; ignored when loading
    arrays = "champion.npz"   # only with array parameters; relative to this file

    [params]                  # one key per non-array parameter
    threshold = 30
"""

import hashlib
import io
import tomllib
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import tomli_w

from flip_seven_bots.provenance import git_commit

from . import kinds
from .base import Bot, parameter_values

_KEYS = {'kind', 'name', 'commit', 'arrays', 'params'}


@dataclass(frozen=True)
class BotSpec:
    """A bot's class and parameters, without a constructed bot.

    Call a spec with a random state to construct a fresh bot for one game.
    Specs pickle, so tournaments can send them to worker processes.
    """

    name: str
    """Display name."""

    bot_type: type[Bot]

    params: dict[str, object]
    """``__init__`` arguments other than ``random_state``; shared, not copied,
    with every bot constructed."""

    source: str | None = None
    """The bot name or path this spec was loaded from, if any."""

    sha256: str | None = None
    """Hash of the bot file's TOML followed by its NPZ bytes, if loaded."""

    def __call__(self, random_state: int | None) -> Bot:
        """Construct a fresh bot with these parameters."""
        # Registration and from_bot check that __init__ accepts random_state.
        bot_type = cast('Callable[..., Bot]', self.bot_type)
        return bot_type(**self.params, random_state=random_state)

    @classmethod
    def from_bot(cls, bot: Bot, *, name: str) -> BotSpec:
        """The spec of ``bot``, read from the attributes storing its parameters."""
        return cls(name=name, bot_type=type(bot), params=parameter_values(bot))

    @classmethod
    def load(cls, path: str | Path) -> BotSpec:
        """Load a bot file and its NPZ file, if any.

        Raises ``ValueError`` starting with ``path`` for any problem, as
        described in ``loads``.
        """
        path = Path(path)
        try:
            toml_bytes = _read(path, 'bot file')
            try:
                toml = toml_bytes.decode()
            except UnicodeDecodeError as error:
                raise ValueError(f'invalid TOML: {error}') from error
            arrays_name = _parse(toml).get('arrays')
            arrays = None
            if arrays_name is not None:
                arrays_path = path.parent / arrays_name
                arrays = _read(arrays_path, f'arrays file {arrays_path}')
            return cls.loads(toml, arrays, source=str(path))
        except ValueError as error:
            raise ValueError(f'{path}: {error}') from error

    @classmethod
    def loads(
        cls, toml: str, arrays: bytes | None = None, *, source: str | None = None
    ) -> BotSpec:
        """Build a spec from bot file TOML and, if it has any, its NPZ bytes.

        Raises ``ValueError`` if a key, kind, parameter or array is missing,
        unknown or of the wrong type, or the bot rejects its parameters.
        """
        data = _parse(toml)
        try:
            bot_type = kinds.bot_type(data['kind'])
        except KeyError:
            raise ValueError(
                f'unknown kind {data["kind"]!r}; choose from {", ".join(kinds.kinds())}'
            ) from None
        declared = kinds.parameters(bot_type)
        array_names = {
            name for name, hint in declared.items() if kinds.is_array_type(hint)
        }
        values = _decode_params(data.get('params', {}), declared, array_names)
        if 'arrays' in data:
            if arrays is None:
                raise ValueError('missing arrays data')
            values |= _decode_arrays(arrays, array_names)
        elif array_names:
            raise ValueError(
                f'missing arrays file for {", ".join(sorted(array_names))}'
            )
        elif arrays is not None:
            raise ValueError('unexpected arrays data')

        spec = cls(
            name=data['name'],
            bot_type=bot_type,
            params={name: values[name] for name in declared},
            source=source,
            sha256=hashlib.sha256(toml.encode() + (arrays or b'')).hexdigest(),
        )
        try:
            spec(None)
        except (TypeError, ValueError) as error:
            raise ValueError(f'invalid parameters: {error}') from error
        return spec

    def dump(self, path: str | Path) -> None:
        """Write a bot file to ``path``, a ``.toml`` file.

        Array parameters go to an NPZ file beside it with the same stem.
        Nothing is written if ``dumps`` raises.
        """
        path = Path(path)
        if path.suffix != '.toml':
            raise ValueError(f'bot file {path} must end in .toml')
        arrays_path = path.with_suffix('.npz')
        toml, arrays = self.dumps(arrays_name=arrays_path.name)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Bytes, not text, so the file hashes as the TOML that dumps checked.
        path.write_bytes(toml.encode())
        if arrays is not None:
            arrays_path.write_bytes(arrays)

    def dumps(self, *, arrays_name: str = 'arrays.npz') -> tuple[str, bytes | None]:
        """Return bot file TOML and, with array parameters, NPZ bytes.

        The TOML refers to the NPZ file as ``arrays_name`` and records the
        current git commit. Raises ``ValueError`` if ``bot_type`` is not
        registered, or the result would not load back with ``loads``.
        """
        kind = kinds.kind_of(self.bot_type)
        if kind is None:
            raise ValueError(
                f'{self.bot_type.__name__} is not a registered bot kind; '
                'register it first'
            )
        declared = kinds.parameters(self.bot_type)
        _check_names('parameters', self.params.keys(), declared.keys())
        data: dict[str, object] = {
            'kind': kind,
            'name': self.name,
            'commit': git_commit(),
        }
        params: dict[str, object] = {}
        arrays: dict[str, np.ndarray] = {}
        for name, hint in declared.items():
            if kinds.is_array_type(hint):
                arrays[name] = np.asarray(self.params[name])
            else:
                params[name] = _encode(self.params[name])
        if arrays:
            data['arrays'] = arrays_name
        if params:
            data['params'] = params
        toml = tomli_w.dumps(data)
        npz = None
        if arrays:
            with io.BytesIO() as buffer:
                np.savez(buffer, allow_pickle=False, **arrays)
                npz = buffer.getvalue()
        # Loading back applies every check, including the bot's own.
        type(self).loads(toml, npz)
        return toml, npz


def _read(path: Path, description: str) -> bytes:
    try:
        return path.read_bytes()
    except OSError as error:
        raise ValueError(f'cannot read {description} ({error.strerror})') from error


def _parse(toml: str) -> dict[str, Any]:
    """Parse bot file TOML, checking its top-level keys."""
    try:
        data = tomllib.loads(toml)
    except tomllib.TOMLDecodeError as error:
        raise ValueError(f'invalid TOML: {error}') from error
    if unknown := data.keys() - _KEYS:
        raise ValueError(f'unknown keys: {", ".join(sorted(unknown))}')
    for key in _KEYS - {'params'}:
        if key in data and not isinstance(data[key], str):
            raise ValueError(f'{key} must be a string')
    for key in ('kind', 'name'):
        if key not in data:
            raise ValueError(f'missing {key}')
    if not data['name'].strip():
        raise ValueError('name must not be blank')
    if not isinstance(data.get('params', {}), dict):
        raise ValueError('params must be a table')  # noqa: TRY004 - bad file content
    return data


def _check_names(what: str, found: Collection[str], expected: Collection[str]) -> None:
    if missing := set(expected) - set(found):
        raise ValueError(f'missing {what}: {", ".join(sorted(missing))}')
    if unknown := set(found) - set(expected):
        raise ValueError(f'unknown {what}: {", ".join(sorted(unknown))}')


def _decode_params(
    params: Mapping[str, object], declared: Mapping[str, object], array_names: set[str]
) -> dict[str, object]:
    _check_names('parameters', params.keys(), declared.keys() - array_names)
    return {
        name: _decode(name, declared[name], value) for name, value in params.items()
    }


def _decode_arrays(npz: bytes, names: set[str]) -> dict[str, np.ndarray]:
    try:
        with np.load(io.BytesIO(npz), allow_pickle=False) as arrays:
            _check_names('arrays', arrays.files, names)
            return {name: arrays[name] for name in names}
    except (OSError, EOFError) as error:
        raise ValueError(f'invalid arrays file: {error}') from error


def _decode(name: str, hint: object, value: object) -> object:
    """A TOML value as the declared parameter type, or ``ValueError``."""
    item_type = kinds.tuple_item_type(hint)
    if item_type is not None:
        if not isinstance(value, list):
            raise ValueError(f'parameter {name!r} must be an array')
        return tuple(_decode_scalar(name, item_type, item) for item in value)
    assert isinstance(hint, type)
    return _decode_scalar(name, hint, value)


def _decode_scalar(name: str, expected: type, value: object) -> object:
    # bool is a subclass of int, so it is never accepted for numbers.
    if expected is float and type(value) is int:
        return float(value)
    if type(value) is not expected:
        raise ValueError(
            f'parameter {name!r} must be {expected.__name__}, '
            f'not {type(value).__name__}'
        )
    return value


def _encode(value: object) -> object:
    """A parameter value as TOML; ``loads`` checks its type."""
    if isinstance(value, tuple):
        return [_encode(item) for item in value]
    return value.item() if isinstance(value, np.generic) else value
