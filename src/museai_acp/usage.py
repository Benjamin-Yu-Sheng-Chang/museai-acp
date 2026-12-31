"""How much of the muse.ai weekly limit is used, as Settings > General > Usage shows it.

muse.ai has no route for this in muse-cli. Its page calls a Next.js server action, a POST
that only reads, so this sends no message and costs no quota. The id of the action can
change with every release of the page; then it is read again from the scripts of the page.
"""

from __future__ import annotations

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from .config import Config

URL = "https://muse.ai/"
_ACTION = "fetchSubscriptionAction"
_ACTION_RE = re.compile(r'\("([0-9a-f]{40,44})",[^()]{0,120}"' + _ACTION + r'"\)')
_SCRIPT_RE = re.compile(r"static/(?:immutable/)?chunks/[\w.~-]+\.js")
_TIMEOUT = 20


class UsageError(Exception):
    """The usage could not be read; the message is shown to the user."""


def read_usage(config: Config, session: Any = None) -> dict[str, Any]:
    """``{"plan", "used_percent", "resets_at", "at"}``; percent and reset are None without a limit."""
    from muse_cli import gateway

    if session is None:
        from curl_cffi import requests

        session = requests.Session(impersonate="chrome")
    try:
        headers = gateway._hatch_headers(gateway.load_cookies(str(config.cookies_file)))
    except (OSError, gateway.AuthError) as exc:
        raise UsageError("not signed in; run `museai-acp login`") from exc

    saved = config.state_dir / "usage-action"
    try:
        action = saved.read_text(encoding="ascii").strip()
    except (OSError, ValueError):
        action = ""
    # curl_cffi's errors can hold the request, so only their kind is passed on.
    try:
        answer = _call(session, headers, action) if action else None
        if answer is None:
            action = _find_action(session, headers)
            answer = _call(session, headers, action)
            if answer is None:
                raise UsageError("muse.ai no longer answers the usage request")
            _save(saved, action)
    except OSError as exc:
        raise UsageError(f"muse.ai could not be reached ({type(exc).__name__})") from None
    return _parse(answer)


def _call(session: Any, headers: dict, action: str) -> str | None:
    """The answer, or None when muse.ai does not know this id."""
    response = session.post(URL, timeout=_TIMEOUT, data='[{"includeAgreement":false}]', headers={
        **{name.lower(): value for name, value in headers.items()}, "next-action": action, "accept": "text/x-component",
        "content-type": "text/plain;charset=UTF-8",
    })
    if response.headers.get("x-nextjs-action-not-found") or response.status_code == 404:
        return None
    if response.status_code != 200:
        raise UsageError(f"muse.ai answered with HTTP {response.status_code}")
    return response.text


def _find_action(session: Any, headers: dict) -> str:
    page = session.get(URL, headers=headers, timeout=_TIMEOUT).text
    scripts = list(dict.fromkeys(_SCRIPT_RE.findall(page)))

    def look(path: str) -> str | None:
        # Public files: they are fetched without the login.
        match = _ACTION_RE.search(session.get(f"{URL}_next/{path}", timeout=_TIMEOUT).text)
        return match and match.group(1)

    with ThreadPoolExecutor(8) as pool:
        found = next(filter(None, pool.map(look, scripts)), None)
        pool.shutdown(cancel_futures=True)
    if not found:
        raise UsageError("the usage request was not found on muse.ai; is the login still valid?")
    return found


def _save(path: Path, action: str) -> None:
    try:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        path.write_text(action, encoding="ascii")
    except OSError:
        pass  # it is only looked up again


def _parse(answer: str) -> dict[str, Any]:
    for line in answer.splitlines():
        try:
            value = json.loads(line.partition(":")[2])
        except ValueError:
            continue
        found = value.get("subscription") if isinstance(value, dict) else None
        if not isinstance(found, dict):
            continue
        usage = found.get("usage") or {}
        percent, resets = usage.get("percentUsed"), usage.get("resetsAt")
        metered = usage.get("state") == "METERED" and isinstance(percent, (int, float))
        return {"plan": found.get("usageRowLabel"), "used_percent": percent if metered else None,
                "resets_at": resets if metered else None, "at": int(time.time())}
    raise UsageError("muse.ai told no usage; is the login still valid?")
