"""Session logs: append-only JSONL in Claude Code's transcript format.

``<root>/projects/<cwd with every non-alphanumeric as "-">/<session id>.jsonl``, one
message per line, linked by ``uuid`` / ``parentUuid``. Tools that read Claude Code
transcripts can read these. The only addition is a ``museai-state`` line (mode,
approval, compaction summary), written when one of those changes.

In memory a session is a list of entries: ``{"role": "user"|"assistant", "text"}``,
``{"role": "call", "id", "name", "input"}`` and ``{"role": "result", "id", "text", "ok"}``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import uuid
from datetime import UTC, datetime
from pathlib import Path

from . import __version__

log = logging.getLogger(__name__)

_ID_RE = re.compile(r"[A-Za-z0-9_-]{1,128}")
_COMMAND_RE = re.compile(r"\s*/[A-Za-z][\w-]*(?:\s|$)")
_STATE_TYPE = "museai-state"
_STATE_KEYS = ("mode", "approval", "summary")


def bounded_text(text: str, limit: int) -> str:
    """Cut to ``limit`` UTF-8 bytes, with a visible marker."""
    raw = text.encode("utf-8")
    if len(raw) <= limit:
        return text
    note = "\n[truncated]"
    return raw[:max(0, limit - len(note))].decode("utf-8", errors="ignore") + note


def is_command(text: str) -> bool:
    """``/mode x`` is a command for the adapter; a path such as ``/var/x`` is not."""
    return _COMMAND_RE.match(text) is not None


def default_state_dir() -> Path:
    override = (os.environ.get("MUSEAI_STATE_DIR") or "").strip()
    return Path(override).expanduser() if override else Path.home() / ".museai_acp"


def _folder_name(cwd: str) -> str:
    name = re.sub(r"[^A-Za-z0-9]", "-", cwd)
    if len(name) <= 200:
        return name
    return f"{name[:200]}-{hashlib.sha256(cwd.encode()).hexdigest()[:12]}"


def _same_folder(a: str, b: str) -> bool:
    return os.path.normcase(os.path.realpath(a)) == os.path.normcase(os.path.realpath(b))


def _records(path: Path):
    """Valid JSON objects in a log. A line cut off by a crash is skipped."""
    with path.open("rb") as source:
        for line in source:
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if isinstance(record, dict):
                yield record


def _entries(record: dict) -> list[dict]:
    role, message = record.get("type"), record.get("message")
    if role not in ("user", "assistant") or not isinstance(message, dict):
        return []
    content = message.get("content")
    if isinstance(content, str):
        return [{"role": role, "text": content}]
    found = []
    for block in content if isinstance(content, list) else []:
        kind = block.get("type") if isinstance(block, dict) else None
        if kind == "text" and isinstance(block.get("text"), str):
            found.append({"role": role, "text": block["text"]})
        elif kind == "tool_use" and isinstance(block.get("input"), dict):
            found.append({"role": "call", "id": str(block.get("id")),
                          "name": str(block.get("name")).lower(), "input": block["input"]})
        elif kind == "tool_result":
            found.append({"role": "result", "id": str(block.get("tool_use_id")),
                          "text": str(block.get("content") or ""), "ok": not block.get("is_error")})
    return found


def _message(entry: dict) -> tuple[str, dict]:
    """(line type, API-style message) for one entry."""
    role = entry["role"]
    if role == "user":
        return "user", {"role": "user", "content": entry["text"]}
    if role == "result":
        return "user", {"role": "user", "content": [{
            "type": "tool_result", "tool_use_id": entry["id"], "content": entry["text"],
            "is_error": not entry["ok"]}]}
    block = ({"type": "text", "text": entry["text"]} if role == "assistant" else
             {"type": "tool_use", "id": entry["id"], "name": entry["name"].capitalize(),
              "input": entry["input"]})
    return "assistant", {
        "id": f"msg_{uuid.uuid4().hex}", "type": "message", "role": "assistant",
        "model": "muse.ai", "content": [block],
        "stop_reason": "end_turn" if role == "assistant" else "tool_use", "stop_sequence": None,
        "usage": {"input_tokens": 0, "output_tokens": 0},
    }


class SessionStore:
    def __init__(self, directory: Path, *, enabled: bool = True):
        self.directory = Path(directory)
        self.enabled = enabled
        self._last: dict[str, tuple[str | None, dict]] = {}  # id -> (last uuid, last state)

    def _find(self, session_id: str) -> Path | None:
        if not _ID_RE.fullmatch(session_id):
            return None
        return next((self.directory / "projects").glob(f"*/{session_id}.jsonl"), None)

    def load(self, session_id: str) -> dict | None:
        """``{"entries", "mode", "approval", "summary"}``, or None."""
        if not self.enabled:
            return None
        entries: list[dict] = []
        state: dict = {}
        last = None
        try:
            path = self._find(session_id)
            if path is None:
                return None
            for record in _records(path):
                if record.get("type") == _STATE_TYPE:
                    state = {key: str(record.get(key) or "") for key in _STATE_KEYS}
                    continue
                found = _entries(record)
                if found:
                    entries += found
                    last = record.get("uuid") or last
        except OSError as exc:
            log.warning("cannot load session %s: %s", session_id, exc)
            return None
        if not entries:
            return None
        self._last[session_id] = (last, state)
        return {**dict.fromkeys(_STATE_KEYS, ""), **state, "entries": entries}

    def list(self, cwd: str | None = None) -> list[dict]:
        """Sessions with at least one real message, newest first."""
        found = []
        for path in (self.directory / "projects").glob("*/*.jsonl") if self.enabled else ():
            try:
                folder = title = None
                for record in _records(path):
                    folder = folder or record.get("cwd")
                    if folder and cwd is not None and not _same_folder(folder, cwd):
                        break
                    title = next((e["text"] for e in _entries(record)
                                  if e["role"] == "user" and not is_command(e["text"])), None)
                    if title:
                        found.append({"session_id": path.stem, "cwd": folder or "",
                                      "title": " ".join(title.split())[:80],
                                      "updated_at": path.stat().st_mtime})
                        break
            except OSError as exc:
                log.warning("cannot read session %s: %s", path.name, exc)
        return sorted(found, key=lambda r: r["updated_at"], reverse=True)

    def append(self, session_id: str, cwd: str, entries: list[dict], state: dict) -> bool:
        """Add entries, and the state if it changed. False when nothing could be saved.

        The file appears with the first entry, so unused sessions leave nothing behind.
        """
        parent, saved = self._last.get(session_id, (None, None))
        if not self.enabled or (not entries and (saved is None or state == saved)):
            return True
        now = datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")
        lines = []
        for entry in entries:
            kind, message = _message(entry)
            line = {"parentUuid": parent, "isSidechain": False, "userType": "external",
                    "cwd": cwd, "sessionId": session_id, "version": __version__,
                    "gitBranch": "", "type": kind, "message": message,
                    "uuid": str(uuid.uuid4()), "timestamp": now}
            parent = line["uuid"]
            lines.append(line)
        if state != saved:
            lines.append({"type": _STATE_TYPE, "sessionId": session_id, "timestamp": now, **state})
        # "replace": a lone surrogate from a broken paste must not lose the message.
        data = "".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines).encode(
            "utf-8", "replace")
        try:
            if not _ID_RE.fullmatch(session_id):
                raise OSError("invalid session id")
            path = self._find(session_id)
            if path is None:
                path = self.directory / "projects" / _folder_name(cwd) / f"{session_id}.jsonl"
                for folder in (self.directory, path.parent.parent, path.parent):
                    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
            with open(os.open(path, os.O_RDWR | os.O_APPEND | os.O_CREAT, 0o600), "r+b") as output:
                if output.seek(0, os.SEEK_END):
                    output.seek(-1, os.SEEK_END)
                    if output.read(1) != b"\n":  # a line cut off by a crash
                        data = b"\n" + data
                output.write(data)
        except OSError as exc:
            log.warning("cannot save session %s: %s", session_id, exc)
            return False
        self._last[session_id] = (parent, dict(state))
        return True
