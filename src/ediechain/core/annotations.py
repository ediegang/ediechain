from __future__ import annotations

import inspect
from annotationlib import Format, ForwardRef, get_annotations
from functools import cache
from types import FunctionType
from typing import Annotated, Any, get_args, get_origin


class _TransparentMarker: ...


class _IgnoreMarker: ...


type Transparent[T] = Annotated[T, _TransparentMarker]
type Ignore[T] = Annotated[T, _IgnoreMarker]


@cache
def policies(fn: Any) -> tuple[frozenset[str], frozenset[str]]:
    transparent: set[str] = set()
    ignore: set[str] = set()
    if not isinstance(fn, FunctionType):
        return frozenset(), frozenset()
    parameters = inspect.signature(fn, annotation_format=Format.FORWARDREF).parameters
    # FORWARDREF leaves a name that does not resolve as a ForwardRef, which carries no policy.
    for name, hint in get_annotations(fn, format=Format.FORWARDREF).items():
        if isinstance(hint, str):
            hint = ForwardRef(hint, owner=fn).evaluate(format=Format.FORWARDREF)
        if get_origin(hint) not in {Transparent, Ignore}:
            continue
        marks = {get_origin(hint), get_origin(get_args(hint)[0])} & {Transparent, Ignore}
        if len(marks) > 1:
            raise TypeError(f"{fn.__qualname__}: parameter {name!r} is both Transparent and Ignore")
        if Ignore in marks:
            ignore.add(name)
        elif parameters[name].default is inspect.Parameter.empty:
            raise TypeError(f"{fn.__qualname__}: parameter {name!r} is Transparent but has no default")
        else:
            transparent.add(name)
    return frozenset(transparent), frozenset(ignore)
