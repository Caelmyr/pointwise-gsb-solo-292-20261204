"""Common physical and interchange contracts for microscope originals."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import PurePosixPath
import re


class EvidenceError(ValueError):
    """The input does not support the requested measurement."""

    def __init__(self, message, status=422):
        super().__init__(message)
        self.status = status


def require(condition, message, status=422):
    if not condition:
        raise EvidenceError(message, status)


def digest(content):
    return hashlib.sha256(content).hexdigest()


def canonical(value):
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False,
    ).encode('utf-8')


def number(value, label, low, high):
    require(type(value) in (int, float), f'{label} must be a finite measurement.')
    require(math.isfinite(value) and low <= value <= high, f'{label} must be in [{low}, {high}].')
    return float(value)


def integer(value, label, low, high):
    require(type(value) is int and low <= value <= high, f'{label} must be an integer in [{low}, {high}].')
    return value


def text(value, label, maximum=120):
    require(isinstance(value, str) and 0 < len(value.strip()) <= maximum, f'{label} must be present.')
    require(all(char >= ' ' for char in value), f'{label} contains a control character.')
    return value.strip()


def object_of(value, label):
    require(isinstance(value, dict), f'{label} must be a JSON object.')
    return value


def array_of(value, label, minimum, maximum):
    require(isinstance(value, list) and minimum <= len(value) <= maximum,
            f'{label} requires {minimum} to {maximum} items.')
    return value


def position(value, width, height, label='Native position'):
    x, y = array_of(value, label, 2, 2)
    return [number(x, f'{label} x', 0, width - 1), number(y, f'{label} y', 0, height - 1)]


def box(value, width, height, label='Native region'):
    x0, y0, x1, y1 = array_of(value, label, 4, 4)
    x0 = integer(x0, 'Left edge', 0, width - 1)
    y0 = integer(y0, 'Top edge', 0, height - 1)
    x1 = integer(x1, 'Right boundary', x0 + 1, width)
    y1 = integer(y1, 'Bottom boundary', y0 + 1, height)
    return x0, y0, x1, y1


def optional_number(options, name, default, low, high):
    return number(options.get(name, default), name.replace('_', ' ').capitalize(), low, high)


def optional_integer(options, name, default, low, high):
    return integer(options.get(name, default), name.replace('_', ' ').capitalize(), low, high)


def member_name(value):
    require(isinstance(value, str) and 0 < len(value) <= 120, 'Invalid native archive member name.')
    require(bool(re.fullmatch(r'[a-zA-Z0-9_.\-/]+', value)), 'The native member name contains unsupported characters.')
    path = PurePosixPath(value)
    require(not path.is_absolute() and '..' not in path.parts and str(path) == value,
            'The native archive has a noncanonical member name.')
    return value


def reference_key(value, label='Reference'):
    raw = text(value, label, 80)
    require(bool(re.fullmatch(r'[a-zA-Z0-9_.\-]+', raw)), f'{label} may only contain identifier characters.')
    return raw


def strict_keys(value, allowed, label):
    names = set(value)
    unknown = names - set(allowed)
    require(not unknown, f'{label} has unknown fields: {", ".join(sorted(unknown))}.')
    return value


def checked_settings(value, defaults, operation):
    settings = object_of(value, f'{operation} settings')
    strict_keys(settings, defaults, f'{operation} settings')
    return defaults | settings


def choice(value, choices, label):
    require(isinstance(value, str) and value in choices, f'{label} must be one of {", ".join(choices)}.')
    return value


def json_object(payload, label):
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, f'{label} contains a repeated key.')
            result[key] = value
        return result

    def wrong_constant(value):
        raise EvidenceError(f'{label} contains {value}, which is not a finite measurement.')

    try:
        parsed = json.loads(payload, object_pairs_hook=pairs, parse_constant=wrong_constant)
    except (UnicodeError, json.JSONDecodeError) as error:
        raise EvidenceError(f'{label} could not be read as UTF-8 JSON.') from error
    return object_of(parsed, label)
