"""On/off settings from environment variables, parsed strictly.

A value that is neither a clear yes nor a clear no stops the server at start,
instead of silently counting as "off": a typo must not switch a protection
off (or on) without anyone noticing.
"""

from __future__ import annotations

import os

_TRUE = ("1", "true", "yes", "on")
_FALSE = ("0", "false", "no", "off")


def env_flag(name: str, default: bool = False) -> bool:
    """The variable as a bool; unset or empty means `default`. Accepts
    1/true/yes/on and 0/false/no/off, in any case; anything else raises."""
    value = os.environ.get(name, "").strip().lower()
    if not value:
        return default
    if value in _TRUE:
        return True
    if value in _FALSE:
        return False
    raise RuntimeError(
        f"{name}={os.environ[name]!r} is not understood: use one of "
        f"{', '.join(_TRUE)} or {', '.join(_FALSE)}."
    )
