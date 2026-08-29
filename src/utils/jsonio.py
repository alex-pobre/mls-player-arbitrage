"""JSON writing that does not silently turn a False into a truthy string.

Every report in this project is written with ``json.dumps(..., default=str)``,
which is the obvious way to make numpy and pandas scalars serialisable. It is
also a trap, and it sprang during the Phase 5 review:

    "trend_survives": np.False_          ->   "trend_survives": "False"

``default`` is called for any object the encoder cannot handle natively, and
``numpy.bool_`` is one of those. So a failed robustness check was written to
disk as the **string** ``"False"``, the report read it back, and ``if survives:``
was true — a coverage confound that had *not* survived its check was rendered as
one that had.

The failure mode is the dangerous kind: no exception, no warning, a plausible
document, and a conclusion inverted. And it can only ever go one way, because
``"False"`` is truthy and there is no string that is falsy.

So numpy scalars are converted to their Python equivalents *before* the fallback
runs, and the fallback itself refuses rather than stringifies — an unknown type
in a results document is a bug to fix, not a repr to paper over.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def to_builtin(value: Any) -> Any:
    """Convert a numpy or pandas scalar to the Python type it stands for.

    Raises for anything unrecognised. That is deliberate: the alternative is
    ``str(value)``, which is how a boolean became a string in the first place.
    """
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        # NaN and infinity are not JSON; None says "no value", which is what
        # they mean here and what every consumer already handles.
        f = float(value)
        return f if np.isfinite(f) else None
    if isinstance(value, np.ndarray):
        return [to_builtin(v) for v in value.tolist()]
    if isinstance(value, (dt.date, dt.datetime, pd.Timestamp)):
        return value.isoformat()
    if isinstance(value, pd.Timedelta):
        return value.isoformat()
    if value is pd.NaT or value is pd.NA:
        return None
    if isinstance(value, (set, frozenset)):
        return sorted(value, key=str)
    raise TypeError(
        f"{type(value).__name__} is not JSON-serialisable. Convert it at the "
        f"point it is created rather than letting an encoder guess -- a guess "
        f"is how np.False_ became the truthy string 'False'."
    )


def dumps(obj: Any, **kwargs) -> str:
    kwargs.setdefault("indent", 2)
    kwargs.setdefault("allow_nan", False)
    return json.dumps(obj, default=to_builtin, **kwargs)


def write(obj: Any, path: str | Path, **kwargs) -> Path:
    """Serialise ``obj`` to ``path``, failing loudly on an unconvertible type."""
    p = Path(path)
    p.write_text(dumps(obj, **kwargs), encoding="utf-8")
    return p
