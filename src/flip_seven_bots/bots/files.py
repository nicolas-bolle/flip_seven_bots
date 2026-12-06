"""Bot specifications and their TOML/NPZ serialization."""

import hashlib
import io
import tomllib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
import tomli_w

from flip_seven_bots.provenance import git_commit

from . import kinds
from .base import Bot, parameter_values

_KEYS = {'kind', 'name', 'commit', 'arrays', 'params'}


@dataclass(frozen=True)
class BotSpec:
    """A bot's configuration; call it to construct a bot for a game.

    ``source`` and ``sha256`` describe the loaded file, if any. Parameter
    values, including arrays, are shared with constructed bots.
    """

    name: str
    bot_type: type[Bot]
    params: dict[str, object]
    source: str | None = None
    sha256: str | None = None

    def __call__(self, random_state: int | None) -> Bot:
        bot_type = cast('Callable[..., Bot]', self.bot_type)
        return bot_type(**self.params, random_state=random_state)

    @classmethod
    def from_bot(cls, bot: Bot, *, name: str) -> BotSpec:
        """Capture a bot's constructor parameters without retaining the bot."""
        return cls(name=name, bot_type=type(bot), params=parameter_values(bot))

    @classmethod
    def load(cls, path: str | Path) -> BotSpec:
        """Load a TOML file and its optional NPZ, with path-qualified errors."""
        path = Path(path)
        try:
            try:
                toml_bytes = path.read_bytes()
            except OSError as error:
                raise ValueError(f'cannot read bot file ({error.strerror})') from error
            data = _parse_toml(toml_bytes)
            arrays_bytes = None
            if 'arrays' in data:
                npz_path = path.parent / data['arrays']
                try:
                    arrays_bytes = npz_path.read_bytes()
                except OSError as error:
                    raise ValueError(
                        f'cannot read arrays file {npz_path} ({error.strerror})'
                    ) from error
            return _load_spec(cls, data, toml_bytes, arrays_bytes, str(path))
        except ValueError as error:
            raise ValueError(f'{path}: {error}') from error

    @classmethod
    def loads(
        cls,
        toml_bytes: bytes,
        arrays_bytes: bytes | None = None,
        *,
        source: str | None = None,
    ) -> BotSpec:
        """Deserialize TOML bytes and their optional NPZ bytes without file access."""
        data = _parse_toml(toml_bytes)
        return _load_spec(cls, data, toml_bytes, arrays_bytes, source)

    def dump(self, path: str | Path) -> None:
        """Write TOML and, for array parameters, an adjacent NPZ file."""
        path = Path(path)
        npz_path = path.with_suffix('.npz')
        toml_bytes, arrays_bytes = self.dumps(arrays_name=npz_path.name)
        if arrays_bytes is not None and npz_path == path:
            raise ValueError('bot file and arrays file must have different paths')
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(toml_bytes)
        if arrays_bytes is not None:
            npz_path.write_bytes(arrays_bytes)

    def dumps(self, *, arrays_name: str = 'arrays.npz') -> tuple[bytes, bytes | None]:
        """Serialize to TOML bytes and optional NPZ bytes without writing files.

        ``arrays_name`` is the filename recorded in TOML when arrays are present.
        """
        kind = kinds.kind_of(self.bot_type)
        if kind is None:
            raise ValueError(
                f'{self.bot_type.__name__} is not a registered bot kind; register it first'
            )
        declared = kinds.parameters(self.bot_type)
        if missing := declared.keys() - self.params.keys():
            raise ValueError(f'missing parameters: {", ".join(sorted(missing))}')
        if unknown := self.params.keys() - declared.keys():
            raise ValueError(f'unknown parameters: {", ".join(sorted(unknown))}')
        data: dict[str, object] = {
            'kind': kind,
            'name': self.name,
            'commit': git_commit(),
        }
        params: dict[str, object] = {}
        arrays: dict[str, np.ndarray] = {}
        for field, hint in declared.items():
            value = self.params[field]
            if kinds.is_array_type(hint):
                if not isinstance(value, np.ndarray):
                    raise ValueError(f'parameter {field!r} must be an ndarray')
                arrays[field] = value
            elif kinds.tuple_item_type(hint) is not None:
                if not isinstance(value, tuple):
                    raise ValueError(f'parameter {field!r} must be a tuple')
                params[field] = [_to_toml(item) for item in value]
                _from_toml(field, hint, params[field])
            else:
                params[field] = _to_toml(value)
                _from_toml(field, hint, params[field])
        arrays_bytes = None
        if arrays:
            data['arrays'] = arrays_name
            with io.BytesIO() as buffer:
                np.savez(buffer, allow_pickle=False, **arrays)
                arrays_bytes = buffer.getvalue()
        if params:
            data['params'] = params
        toml_bytes = tomli_w.dumps(data).encode()
        # Check constructor constraints and array contents before writing anything.
        type(self).loads(toml_bytes, arrays_bytes)
        return toml_bytes, arrays_bytes


def _parse_toml(toml_bytes: bytes) -> dict:
    try:
        data = tomllib.loads(toml_bytes.decode())
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as error:
        raise ValueError(f'invalid TOML: {error}') from error
    if unknown := set(data) - _KEYS:
        raise ValueError(f'unknown keys: {", ".join(sorted(unknown))}')
    for key in _KEYS - {'params'}:
        if key in data and not isinstance(data[key], str):
            raise ValueError(f'{key} must be a string')
    for key in ('kind', 'name'):
        if key not in data:
            raise ValueError(f'missing {key}')
    if not data['name'].strip():
        raise ValueError('name must not be blank')
    return data


def _load_spec(
    cls: type[BotSpec],
    data: dict,
    toml_bytes: bytes,
    arrays_bytes: bytes | None,
    source: str | None,
) -> BotSpec:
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

    if array_names and 'arrays' not in data:
        raise ValueError(f'missing arrays file for {", ".join(sorted(array_names))}')
    if 'arrays' in data:
        if arrays_bytes is None:
            raise ValueError('missing arrays data')
        values |= _load_arrays(arrays_bytes, array_names)
    elif arrays_bytes is not None:
        raise ValueError('unexpected arrays data')

    spec = cls(
        source=source,
        name=data['name'],
        bot_type=bot_type,
        params=values,
        sha256=hashlib.sha256(toml_bytes + (arrays_bytes or b'')).hexdigest(),
    )
    try:
        spec(None)
    except (TypeError, ValueError) as error:
        raise ValueError(f'invalid parameters: {error}') from error
    return spec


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


def _to_toml(value: object) -> object:
    return value.item() if isinstance(value, np.generic) else value
