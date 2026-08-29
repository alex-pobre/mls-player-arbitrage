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
import re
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
        # `.tolist()` already produces Python scalars, so the elements go back
        # through `sanitise` (which handles builtins) rather than through
        # `to_builtin` (which rejects them).
        return value.tolist()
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


def sanitise(obj: Any) -> Any:
    """Walk a structure and convert every scalar before the encoder sees it.

    ``default=`` alone is not enough, and the reason is a detail worth stating:
    ``numpy.float64`` **is** a subclass of ``float``, so the encoder handles it
    natively and ``default`` is never called for it. A NaN therefore slips
    straight through to ``allow_nan``, and a ``numpy.bool_`` — which is *not* a
    subclass of ``bool`` — takes the other path into ``default``. Two numpy
    scalars, two different code paths, one of them silent.

    So the conversion happens up front, on the whole structure, rather than
    being left to a hook that only fires for some of it.
    """
    if isinstance(obj, dict):
        return {str(k): sanitise(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitise(v) for v in obj]
    if isinstance(obj, float):          # covers numpy.float64
        return obj if np.isfinite(obj) else None
    if isinstance(obj, (str, bool, int)) or obj is None:
        return obj
    try:
        return sanitise(to_builtin(obj))
    except TypeError:
        raise


def dumps(obj: Any, **kwargs) -> str:
    kwargs.setdefault("indent", 2)
    kwargs.setdefault("allow_nan", False)
    return json.dumps(sanitise(obj), **kwargs)


def write(obj: Any, path: str | Path, **kwargs) -> Path:
    """Serialise ``obj`` to ``path``, failing loudly on an unconvertible type."""
    p = Path(path)
    p.write_text(dumps(obj, **kwargs), encoding="utf-8")
    return p


# --------------------------------------------------------------------------
# the detector for the CLASS, rather than for the instance
# --------------------------------------------------------------------------
#
# `sanitise` above prevents the fault at the point of writing. That is the fix.
# What follows is the check that the fix held -- run over the documents on disk
# rather than over the code, because the fault produced no exception and no
# warning, and the only place it was ever visible was in the finished document.
#
# The Phase 5 gate response asked for exactly this: a test for the class, and a
# data-quality check that fails loudly when a field that should be a boolean is
# a string. Two rules, deliberately different in kind:
#
#   1. VALUE-BASED, and needs no schema. A string that IS a stringified scalar
#      is a defect wherever it appears, under any key. This is the rule that
#      would have caught `"False"` in a field nobody had thought to declare.
#   2. SCHEMA-BASED, and needs no guesswork. A field NAMED here must hold a
#      boolean or null. Nothing else about it is inferred.
#
# An earlier draft of rule 2 guessed at boolean fields from substrings in the
# key -- `beats_`, `_is_`, `tested` -- and flagged 36 legitimate strings in the
# Phase 5 documents: `"0/5"` under `beats_baseline_in_folds`, which is a tally,
# and `"334 rows is below the pre-set 400-row threshold"` under
# `reason_not_tested`, which is prose. A check with that false-positive rate
# gets switched off, and a check that is switched off is not a check. So the
# boolean fields are declared, and adding one is a visible line of diff.

# Strings that are almost certainly a scalar that went through ``str()``.
# "False" is the one that inverted a conclusion; the rest are the same accident
# with a different scalar, and every one of them is truthy.
STRINGIFIED_SCALARS = frozenset({
    "True", "False", "None", "nan", "NaN", "NAN", "inf", "-inf",
    "Infinity", "-Infinity", "np.True_", "np.False_", "<NA>", "NaT",
})

# Fields that MUST hold a boolean or null. Declared, not inferred.
# `trend_survives` is the field that failed; the rest are its neighbours -- every
# other verdict in this project that a reader would write `if x[...]:` against.
BOOLEAN_FIELDS = frozenset({
    # src/models/validation.py
    "trend_survives", "trend_is_material", "applicable", "always_same_sign",
    "reliable",
    # src/models/uncertainty.py
    "calibrated", "on_target", "usable",
    # src/models/train.py
    "beats_baseline_in_every_fold",
    # src/models/diagnostics.py
    "sign_flips", "matrix_singular", "separate_model_tested",
    # src/data/quality.py
    "blocking", "overlay_enabled",
    # src/evaluation/ -- Phase 6
    "material", "passes", "beats_price_only_in_every_fold",
    "composition_matched", "is_stable", "uses_calibrated_probability",
})


# Tokens a JSON document may not contain outside a string. Python writes these
# when `allow_nan` is left at its default, which `jsonio.dumps` overrides.
_BARE_NON_JSON_LITERAL = re.compile(r'(?<![\w"])(NaN|-?Infinity)(?![\w"])')

def find_stringified_scalars(obj: Any, path: str = "$") -> list[dict]:
    """Every place in a decoded document where a scalar arrived as a string.

    Returns one record per finding, with the JSON path, so a failure names the
    field rather than the file. An empty list is the passing state.
    """
    found: list[dict] = []

    def walk(node: Any, here: str, key: str | None) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                walk(v, f"{here}.{k}", str(k))
            return
        if isinstance(node, (list, tuple)):
            for i, v in enumerate(node):
                walk(v, f"{here}[{i}]", key)
            return
        if isinstance(node, str) and node in STRINGIFIED_SCALARS:
            found.append({"path": here, "value": node,
                          "reason": "a scalar reached the document as a string"})
        elif key in BOOLEAN_FIELDS and not isinstance(node, bool) and node is not None:
            found.append({"path": here, "value": node,
                          "reason": f"`{key}` is declared boolean and holds "
                                    f"{type(node).__name__}"})

    walk(obj, path, None)
    return found


def audit_document(path: str | Path) -> list[dict]:
    """Run :func:`find_stringified_scalars` over a JSON file on disk.

    Used by data-quality check DQ-022, which fails the pipeline loudly if any
    generated results document contains a verdict that is not a verdict.
    """
    p = Path(path)
    try:
        text = p.read_text(encoding="utf-8")
        payload = json.loads(text)
    except (OSError, json.JSONDecodeError) as exc:
        return [{"path": "$", "value": str(exc), "reason": "document unreadable",
                 "document": p.name}]

    findings = find_stringified_scalars(payload)

    # The same accident with the other half of the numpy scalars. `numpy.float64`
    # IS a float subclass, so it never reaches a `default=` hook and is never
    # stringified -- it goes straight through the encoder, and a NaN among them
    # is written as the bare token `NaN`. That is not JSON: Python's own
    # `json.loads` accepts it, and a strict reader anywhere else does not. It
    # leaves no string to find, so the structural rules above cannot see it and
    # the raw text is the only place it shows.
    for token in _BARE_NON_JSON_LITERAL.findall(text):
        findings.append({"path": "$", "value": token,
                         "reason": f"the bare token `{token}` is not JSON; the "
                                   f"writer allowed a non-finite float through"})
    return [{**f, "document": p.name} for f in findings]
