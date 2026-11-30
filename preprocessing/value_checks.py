"""Shared rule for reading numeric cells from the Google Sheet sources.

BLANK   -> "no data yet / no trading": empty, whitespace only, "..", "...",
           "nan", "NaN", "None", or a real NaN/None from pandas.
           parse_number() returns None and callers keep their existing
           blank-cell behavior.
INVALID -> anything else that is not a number after removing surrounding
           spaces, an optional "$" prefix, an optional "%" suffix and
           thousands-separator commas ("1,234.5"). A comma used as a decimal
           point ("58,12") is INVALID. parse_number() raises
           InvalidValueError; callers collect these and call
           raise_if_invalid() before anything is written or published.
"""

from __future__ import annotations

import math
import re
from typing import Iterable

import numpy as np
import pandas as pd

BLANK_TOKENS = frozenset({"", "..", "...", "nan", "NaN", "None"})
MAX_REPORTED = 20

_NUMBER_RE = re.compile(
    r"(?P<sign>[+-]?)\s*\$?\s*"
    r"(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d*)?|\d+(?:\.\d*)?|\.\d+)"
    r"\s*%?"
)


class InvalidValueError(ValueError):
    """A non-blank cell that does not parse as a number."""


def is_blank(token: object) -> bool:
    """True when the cell means 'no data yet' rather than holding a value."""
    if token is None:
        return True
    try:
        if pd.isna(token) is True:  # np.nan, pd.NA, NaT; False for strings
            return True
    except (TypeError, ValueError):
        pass
    return str(token).strip() in BLANK_TOKENS


def parse_number(token: object) -> float | None:
    """Return the cell as a float, None if blank, or raise InvalidValueError."""
    if is_blank(token):
        return None
    if isinstance(token, (int, float, np.integer, np.floating)) and not isinstance(
        token, (bool, np.bool_)
    ):
        value = float(token)
        if not math.isfinite(value):
            raise InvalidValueError(f"Not a finite number: {token!r}")
        return value

    text = str(token).strip()
    match = _NUMBER_RE.fullmatch(text)
    if match is None:
        raise InvalidValueError(f"Not a number: {text!r}")
    return float(match["sign"] + match["num"].replace(",", ""))


def raw_text(token: object) -> str:
    """The cell as it should be shown in an error message."""
    return str(token).strip()


def raise_if_invalid(problems: Iterable[tuple[str, str, str]]) -> None:
    """Raise one ValueError listing every invalid cell (up to MAX_REPORTED).

    Each problem is (what, raw_value, where), e.g.
    ("USD/PHP value", "A52", "2026-11-26").
    """
    problems = list(problems)
    if not problems:
        return
    if len(problems) == 1:
        what, raw, where = problems[0]
        raise ValueError(
            f"Invalid {what} {raw!r} for {where} in the source sheet. "
            "Fix the cell and rerun."
        )
    lines = [
        f"  - {what} {raw!r} for {where}"
        for what, raw, where in problems[:MAX_REPORTED]
    ]
    if len(problems) > MAX_REPORTED:
        lines.append(f"  ... and {len(problems) - MAX_REPORTED} more")
    raise ValueError(
        f"Invalid values in the source sheet ({len(problems)} cells). "
        "Fix the cells and rerun:\n" + "\n".join(lines)
    )
