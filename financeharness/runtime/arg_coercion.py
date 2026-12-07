"""Argument coercion: repair model-emitted args before validation.

A boundary concern at the dispatcher: some models emit a *structured* argument
(list/dict/nested model) as a JSON-encoded **string**, or wrap a lone ``prev:``
reference in a 1-element list. Both repairs here are **schema-driven** (the
request schema is the source of truth for which fields are structured) and run
before chaining + Pydantic validation. Neither raises: an unrepairable value is
left as-is and Pydantic surfaces the path-aware error the model self-corrects
on.

(The aggressive flat-list/URL coercions for the no-schema research tools live
with those tools, not here. This module is the registry path only.)
"""

from __future__ import annotations

import ast
import calendar
import datetime
import json
import math
import re
import types
import typing
from typing import Union

from pydantic import BaseModel

from financeharness.runtime.jsonutil import loads_strict

_CONTAINER_ORIGINS = (list, dict, tuple, set, frozenset)
# `X | None` → types.UnionType; `Optional[X]`/`Union[...]` → typing.Union.
_UNION_ORIGINS = tuple(o for o in (Union, getattr(types, "UnionType", None)) if o is not None)
_REF_PREFIX = "prev:"


def _expects_container(annotation):
    """True when a field's declared type is a structured container.

    These are the types the model might have JSON-stringified: list/dict/tuple/set
    (optionally Optional/Union-wrapped) or a nested Pydantic model.
    """
    origin = typing.get_origin(annotation)
    if origin in _UNION_ORIGINS:
        return any(
            _expects_container(arg) for arg in typing.get_args(annotation) if arg is not type(None)
        )
    if origin in _CONTAINER_ORIGINS or annotation in _CONTAINER_ORIGINS:
        return True
    return isinstance(annotation, type) and issubclass(annotation, BaseModel)


def _is_list_of_scalar(annotation):
    """True when ``annotation`` is ``list[<scalar>]`` (NOT ``list[list[...]]`` /

    ``list[dict[...]]`` / ``list[Model]``), including Optional/Union wrappers.
    Decides whether a ``[<prev: ref>]`` wrapper should be unwrapped.
    """
    origin = typing.get_origin(annotation)
    if origin in _UNION_ORIGINS:
        return any(
            _is_list_of_scalar(arg) for arg in typing.get_args(annotation) if arg is not type(None)
        )
    if not (origin is list or annotation is list):
        return False
    inner_args = typing.get_args(annotation)
    if not inner_args:
        return False  # bare `list`: can't introspect; be conservative
    inner = inner_args[0]
    inner_origin = typing.get_origin(inner)
    if inner_origin in _CONTAINER_ORIGINS or inner in _CONTAINER_ORIGINS:
        return False
    if isinstance(inner, type) and issubclass(inner, BaseModel):
        return False
    if inner_origin in _UNION_ORIGINS:
        return all(
            not (typing.get_origin(a) in _CONTAINER_ORIGINS or a in _CONTAINER_ORIGINS)
            for a in typing.get_args(inner)
            if a is not type(None)
        )
    return True


def coerce_stringified_json(args, schema):
    """Parse stringified-JSON structured fields back to containers, driven by

    ``schema``. Only string values destined for container-typed fields and
    starting with ``[`` or ``{`` are candidates; scalars and non-JSON strings
    pass through untouched. Returns a copy.
    """
    if not isinstance(args, dict):
        return args
    fields = getattr(schema, "model_fields", None)
    if not fields:
        return args
    out = dict(args)
    for name, field_info in fields.items():
        value = out.get(name)
        if name not in out or not isinstance(value, str):
            continue
        if not _expects_container(field_info.annotation):
            continue
        s = value.strip()
        if not s or s[0] not in "[{":
            continue
        try:
            out[name] = loads_strict(s)
        except ValueError:
            continue  # leave as-is; Pydantic surfaces the error
    return out


def coerce_wrapped_ref(args, schema):
    """Unwrap ``[<single prev: ref>]`` to the bare ref for ``list[<scalar>]``

    fields, so the chaining resolver expands it once into a ``list[float]``
    instead of element-by-element into ``list[list[float]]``. Schema-aware: a
    length-1 list under ``list[list[X]]`` stays wrapped. Returns a copy.
    """
    if not isinstance(args, dict):
        return args
    fields = getattr(schema, "model_fields", None)
    if not fields:
        return args
    out = dict(args)
    for name, field_info in fields.items():
        value = out.get(name)
        if name not in out or not isinstance(value, list) or len(value) != 1:
            continue
        elem = value[0]
        if not (isinstance(elem, str) and elem.startswith(_REF_PREFIX)):
            continue
        if _is_list_of_scalar(field_info.annotation):
            out[name] = elem
    return out


# --- Repairs for argument shapes whose intent is clear but which the schema or
# the tool would otherwise reject or misread. The dispatcher applies them only
# when they change the validated call, and records each one it used.

_DATE_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")


class ClampToBounds:
    """Field marker, as in ``Annotated[int, CLAMP_TO_BOUNDS]``: a number past the
    field's ge/le limit is set to the limit instead of being refused.

    For a limit a model oversteps with clear intent, such as a passage count. An
    unmarked field (a computation input) refuses a value outside its range.
    """


CLAMP_TO_BOUNDS = ClampToBounds()


def _json_number_text(part):
    """False for list text a strict JSON parse would refuse: NaN, Infinity, or a
    number too large for a float."""
    try:
        return math.isfinite(float(part))
    except (ValueError, OverflowError):
        return True  # not a number: a plain string


def _list_text(s):
    """A list written as text: "['a', 'b']" (Python quoting) or "[a, b]" (no
    quotes). Returns the list, or None when ``s`` is not bracketed."""
    s = s.strip()
    if not (s.startswith("[") and s.endswith("]")):
        return None
    try:
        value = ast.literal_eval(s)
        if isinstance(value, list):
            # only values strict JSON can carry (no NaN, infinity, complex, sets)
            json.dumps(value, allow_nan=False)
            return value
    except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
        pass
    parts = [p.strip().strip("'\"").strip() for p in s[1:-1].split(",")]
    if not all(_json_number_text(p) for p in parts):
        return None
    return [p for p in parts if p]


def _expects_list(annotation):
    origin = typing.get_origin(annotation)
    if origin in _UNION_ORIGINS:
        return any(_expects_list(a) for a in typing.get_args(annotation) if a is not type(None))
    return origin in (list, tuple, set, frozenset) or annotation in (list, tuple, set, frozenset)


def _bounds(field_info):
    lo = hi = None
    for m in field_info.metadata:
        if getattr(m, "ge", None) is not None:
            lo = m.ge
        if getattr(m, "le", None) is not None:
            hi = m.le
    return lo, hi


def _month_end(s):
    """'2026-02-29' -> '2026-02-28': a day past its month's end moves to the
    month's last day. Other strings come back unchanged."""
    m = _DATE_RE.match(s.strip())
    if not m:
        return s
    y, mo, d = (int(g) for g in m.groups())
    if not (1 <= mo <= 12 and 29 <= d <= 31):
        return s
    try:
        datetime.date(y, mo, d)
        return s
    except ValueError:
        last = calendar.monthrange(y, mo)[1]
        return f"{y:04d}-{mo:02d}-{last:02d}"


def repair_args(args, schema, *, wrap_single=frozenset()):
    """Return ``(repaired_args, repairs)``. ``repairs`` lists one short note per
    field changed. Never raises; values it can't repair stay as they are.
    ``wrap_single`` names the fields where a lone string is wrapped as a one-item
    list: only fields that failed validation as sent with a list-type error
    (several tools split such strings themselves)."""
    if not isinstance(args, dict):
        return args, []
    fields = getattr(schema, "model_fields", None)
    if not fields:
        return args, []
    out = dict(args)
    repairs = []
    for name, field_info in fields.items():
        if name not in out:
            continue
        value = out[name]
        ann = field_info.annotation
        if isinstance(value, str) and _expects_list(ann):
            parsed = _list_text(value)
            if parsed is not None:
                out[name] = parsed
                repairs.append(f"{name}: list written as text read as a list")
            elif name in wrap_single and value.strip():
                out[name] = [value]
                repairs.append(f"{name}: single value read as a one-item list")
            continue
        if isinstance(value, str) and "date" in name:
            fixed = _month_end(value)
            if fixed != value:
                out[name] = fixed
                repairs.append(f"{name}: {value} is not a calendar date, read as {fixed}")
            continue
        if (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and (isinstance(value, int) or math.isfinite(value))
            and any(isinstance(m, ClampToBounds) for m in field_info.metadata)
        ):
            lo, hi = _bounds(field_info)
            if hi is not None and value > hi:
                out[name] = hi
                repairs.append(f"{name}: {value} above the maximum, set to {hi}")
            elif lo is not None and value < lo:
                out[name] = lo
                repairs.append(f"{name}: {value} below the minimum, set to {lo}")
    return out, repairs
