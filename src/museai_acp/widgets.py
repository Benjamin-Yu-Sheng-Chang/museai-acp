"""Remove muse.ai widget markers, which a text-only client cannot render.

The system prompt asks the model not to create widgets; this is the fallback for
when it does anyway.
"""

from __future__ import annotations

import re

_PREFIX = "[[hatch_widget:"
_MARKER_RE = re.compile(r"\[\[hatch_widget:[^\]\n]*\]\]")
_MAX_MARKER_CHARS = 256

WIDGET_ONLY_NOTE = (
    "(muse.ai replied with an interactive widget, which cannot be shown here. "
    "Ask it to repeat the answer as plain text.)"
)


def strip_widgets(text: str) -> str:
    """Remove every complete marker from a finished reply."""
    return _MARKER_RE.sub("", text)


class WidgetFilter:
    """Streaming version: holds back a tail that may still become a marker."""

    __slots__ = ("_held",)

    def __init__(self) -> None:
        self._held = ""

    def feed(self, text: str) -> str:
        text = strip_widgets(self._held + text)
        cut = self._hold_index(text)
        self._held = text[cut:]
        return text[:cut]

    def flush(self) -> str:
        held, self._held = self._held, ""
        return held

    @staticmethod
    def _hold_index(text: str) -> int:
        start = text.rfind("[[")
        if start == -1:
            return len(text) - 1 if text.endswith("[") else len(text)
        tail = text[start:]
        partial = _PREFIX.startswith(tail) or (
            tail.startswith(_PREFIX) and "\n" not in tail and len(tail) <= _MAX_MARKER_CHARS
        )
        if partial:
            return start
        return len(text) - 1 if text.endswith("[") else len(text)
