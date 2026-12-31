"""The only local tool: run one bash command and return its bounded output.

Approval happens in ``acp_server``; nothing here decides whether to run.
"""

from __future__ import annotations

import codecs
import contextlib
import os
import shutil
import subprocess
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field

from .config import Config

TOOL_NAME = "bash"


@dataclass(slots=True)
class ToolResult:
    """What a command returns to the agent loop."""

    ok: bool
    output: str
    meta: dict[str, object] = field(default_factory=dict)

    def to_model_text(self) -> str:
        return f"[{'OK' if self.ok else 'ERROR'}] {self.output}"


def truncate_middle(text: str, limit: int) -> str:
    """Keep the head and tail of *text* so long output cannot blow up context."""
    if limit <= 0 or len(text) <= limit:
        return text
    marker = f"\n\n... [{len(text) - limit} characters elided] ...\n\n"
    keep = max(0, limit - len(marker))
    head = keep // 2
    tail = keep - head
    return text[:head] + marker + text[-tail:] if tail else text[:head] + marker


class BoundedOutput:
    """保留最近的字节；游标使用绝对偏移，便于报告丢失内容。"""

    def __init__(self, limit: int = 1024 * 1024):
        self.limit = max(1, limit)
        self.chunks: deque[bytes] = deque()
        self.size = 0
        self.total = 0

    def append(self, data: bytes) -> None:
        if not data:
            return
        self.total += len(data)
        self.chunks.append(data)
        self.size += len(data)
        while self.size > self.limit:
            excess = self.size - self.limit
            first = self.chunks.popleft()
            if len(first) > excess:
                self.chunks.appendleft(first[excess:])
                self.size -= excess
            else:
                self.size -= len(first)

    def since(self, cursor: int) -> tuple[bytes, int, int]:
        start = self.total - self.size
        dropped = max(0, start - cursor)
        return b"".join(self.chunks)[max(0, cursor - start):], self.total, dropped

    def text(self) -> str:
        raw, _, dropped = self.since(0)
        note = f"[discarded {dropped} oldest output bytes]\n" if dropped else ""
        return note + raw.decode("utf-8", errors="replace")


def run_bash(cwd: str, command: str, timeout_sec: int | None = None, *,
              config: Config | None = None,
              cancel_event: threading.Event | None = None,
              on_output: Callable[[str], None] | None = None) -> ToolResult:
    """Run one bash command with a hard timeout.

    stdout and stderr are combined and truncated head+tail so a runaway command
    cannot consume the whole context window.
    """
    if not command or not command.strip():
        return ToolResult(False, "command must not be empty")

    cap = config.shell_timeout_sec if config else 120
    output_limit = config.shell_output_limit if config else 8000
    timeout = max(1, min(int(timeout_sec or cap), cap))

    started = time.monotonic()
    try:
        proc = subprocess.Popen(
            command,
            shell=True,
            executable=shutil.which("bash") if os.name != "nt" else None,
            cwd=str(cwd),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
            encoding="utf-8",
            **_process_group_kwargs(),
        )
    except OSError as exc:
        return ToolResult(False, f"could not start command: {exc}")

    timed_out = False
    cancelled = False
    outputs = [BoundedOutput(512 * 1024), BoundedOutput(512 * 1024)]
    output_lock = threading.Lock()
    output_length = 0

    def read_stream(stream, chunks):
        nonlocal output_length
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        try:
            while raw := stream.buffer.read1(4096):
                chunk = decoder.decode(raw)
                with output_lock:
                    chunks.append(chunk.encode("utf-8"))
                    output_length += len(raw)
            tail = decoder.decode(b"", final=True)
            with output_lock:
                chunks.append(tail.encode("utf-8"))
        except (OSError, ValueError):
            pass
        finally:
            stream.close()

    readers = [threading.Thread(target=read_stream, args=(stream, chunks), daemon=True)
               for stream, chunks in zip((proc.stdout, proc.stderr), outputs, strict=True)]
    for reader in readers:
        reader.start()
    deadline = started + timeout
    last_callback = started
    reported_length = 0
    try:
        while True:
            now = time.monotonic()
            snapshot = None
            with output_lock:
                elapsed = now - last_callback
                if (on_output is not None and output_length > reported_length
                        and elapsed >= (0.3 if reported_length == 0 else 1.0)):
                    snapshot = "\n".join(chunks.text() for chunks in outputs)
                    reported_length = output_length
                    last_callback = now
            if snapshot is not None:
                try:  # noqa: SIM105 - keep the requested callback exception guard explicit
                    on_output(truncate_middle(snapshot, 4000))
                except Exception:  # noqa: BLE001 - progress callbacks must not fail a tool
                    pass
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                _kill_tree(proc)
                break
            if proc.poll() is not None:
                break
            if time.monotonic() >= deadline:
                timed_out = True
                _kill_tree(proc)
                break
            time.sleep(0.05)
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=0.5)
    except (KeyboardInterrupt, OSError):
        _kill_tree(proc)
        return ToolResult(False, "command was interrupted")
    finally:
        for reader in readers:
            reader.join(timeout=0.5)

    with output_lock:
        stdout, stderr = (chunks.text() for chunks in outputs)

    duration = time.monotonic() - started
    code = proc.returncode

    parts: list[str] = []
    if stdout.strip():
        parts.append(stdout.rstrip())
    if stderr.strip():
        parts.append(("[stderr]\n" if parts else "") + stderr.rstrip())
    if not parts and not cancelled:
        parts.append("(no output)")

    body = "\n".join(parts)
    body = truncate_middle(body, output_limit)

    if cancelled:
        return ToolResult(
            False,
            f"command was cancelled.\n{body}" if body else "command was cancelled",
            meta={"cancelled": True, "duration": duration,
                  "command": command, "exit_code": code},
        )

    if timed_out:
        return ToolResult(
            False,
            f"command timed out after {timeout}s and was killed.\n{body}",
            meta={"timed_out": True, "duration": duration,
                  "command": command, "exit_code": code},
        )

    ok = code == 0
    prefix = "" if ok else f"(exit code {code})\n"
    return ToolResult(
        ok,
        f"{prefix}{body}",
        meta={
            "exit_code": code,
            "duration": duration,
            "timed_out": False,
            "command": command,
        },
    )


def _process_group_kwargs() -> dict[str, object]:
    """Start the child in its own group where the platform supports it."""
    if os.name == "nt":
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    return {"start_new_session": True}


def _kill_tree(proc: subprocess.Popen) -> None:
    """Kill a child and its descendants; a plain kill leaves grandchildren."""
    if os.name == "nt" and proc.poll() is not None:
        return
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10,
                check=False,
            )
        else:
            import signal

            # 独立进程组的 id 等于最初的 pid；组长退出后仍可终止后代。
            os.killpg(proc.pid, signal.SIGKILL)
    except (OSError, subprocess.SubprocessError):
        pass
    with contextlib.suppress(OSError):
        proc.kill()
