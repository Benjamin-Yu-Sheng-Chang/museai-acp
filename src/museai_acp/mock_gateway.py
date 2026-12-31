"""Offline mock upstream.

Purpose: exercise the whole ACP surface — warm pool, streaming, tool loop,
permission prompts, cancellation — with no muse.ai account and no network.

It is a deterministic scripted agent, not a language model. On a coding-looking
request it walks the same path a real agent would:

    1. ask to run one bash command
    2. report the result, or accept the denial

Anything else gets a short canned answer, so `--mock` is safe to leave running
in a UI without pretending to be intelligent.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .config import Config
from .images import Image
from .transport import Cancelled, ReplyChunk, SendResult, TransportStatus

log = logging.getLogger("museai_acp.mock")

_CODING_HINTS = re.compile(
    r"demo|hello|新建|创建|写入|写一?个|运行|run|执行|检查|目录|directory|list|file|脚本|script",
    re.IGNORECASE,
)

_DEMO_CALL = '<muse_tool name="bash">{"command": "echo hello museai-acp"}</muse_tool>'


@dataclass(slots=True)
class _Thread:
    """Per-thread script cursor."""

    thread_id: str
    title: str
    step: int = 0
    deleted: bool = False
    turns: int = 0
    created_at: float = 0.0
    scripted: bool = False
    updated_at: float = 0.0
    extra: dict[str, str] = field(default_factory=dict)


class MockUpstream:
    """In-process fake of :class:`museai_acp.transport.Upstream`."""

    name = "mock"

    def __init__(self, config: Config) -> None:
        self._config = config
        self._threads: dict[str, _Thread] = {}
        self._lock = asyncio.Lock()
        self._started = False
        # Latency knobs so the UI shows streaming rather than an instant blob.
        self._chunk_delay = 0.02
        self._think_delay = 0.15
        self.created_count = 0
        self.deleted_count = 0

    # -- lifecycle ----------------------------------------------------------

    async def start(self) -> None:
        self._started = True
        log.info("mock upstream ready (no muse.ai account required)")

    async def aclose(self) -> None:
        self._started = False

    async def status(self) -> TransportStatus:
        return TransportStatus(
            authenticated=True,
            detail="mock upstream (offline, no muse.ai account needed)",
            vm_id="mock-vm",
            sessions=len(self._threads),
            identity="mock-user",
        )

    # -- threads ------------------------------------------------------------

    async def create_thread(self, title: str) -> str:
        async with self._lock:
            thread_id = f"mock-{uuid.uuid4().hex[:12]}"
            self._threads[thread_id] = _Thread(
                thread_id=thread_id, title=title, created_at=time.time(), updated_at=time.time()
            )
            self.created_count += 1
            log.info("mock: created thread %s (%s)", thread_id, title)
            return thread_id

    async def list_scratch_threads(self) -> list[dict[str, Any]]:
        """返回仍存在的适配器临时线程及其时间戳。"""
        async with self._lock:
            return [{
                "session_id": thread.thread_id, "title": thread.title,
                "created_at_ms": int(thread.created_at * 1000) if thread.created_at else None,
                "updated_at_ms": int(thread.updated_at * 1000) if thread.updated_at else None,
                "status": "idle",
            } for thread in self._threads.values() if thread.title.startswith("museai-acp ")]

    async def close_thread(self, thread_id: str) -> bool:
        async with self._lock:
            thread = self._threads.get(thread_id)
            if thread is None:
                return False
            thread.deleted = True
            self._threads.pop(thread_id, None)
            self.deleted_count += 1
            log.info("mock: deleted thread %s", thread_id)
            return True

    # -- streaming ----------------------------------------------------------

    async def send(self, thread_id: str, text: str,
                   on_chunk: Callable[[ReplyChunk], None] | None = None,
                   cancel: asyncio.Event | None = None,
                   images: tuple[Image, ...] = ()) -> SendResult:
        thread = self._threads.get(thread_id)
        if thread is None:
            raise Cancelled(f"mock thread {thread_id} does not exist")
        thread.turns += 1
        thread.updated_at = time.time()

        reply = f"Received {len(images)} image(s)." if images else self._next_reply(thread, text)
        await self._emit(reply, on_chunk=on_chunk, cancel=cancel)
        return SendResult(text=reply, thread_id=thread_id)

    async def _emit(self, text: str, *,
                    on_chunk: Callable[[ReplyChunk], None] | None,
                    cancel: asyncio.Event | None) -> None:
        """Stream *text* in small pieces, honouring cancellation."""
        await asyncio.sleep(self._think_delay)
        if cancel is not None and cancel.is_set():
            raise Cancelled("cancelled during mock generation")

        if on_chunk is None:
            return

        for index in range(0, len(text), 48):
            if cancel is not None and cancel.is_set():
                raise Cancelled("cancelled during mock streaming")
            piece = text[index : index + 48]
            on_chunk(ReplyChunk(piece, final=False))
            await asyncio.sleep(self._chunk_delay)

    # -- scripted behaviour -------------------------------------------------

    def _next_reply(self, thread: _Thread, user_text: str) -> str:
        """Decide the next reply from the script cursor."""
        stripped = user_text.strip()

        # A tool-result round trip: the adapter sends results back as a user turn.
        if stripped.startswith("Results of your bash commands"):
            return self._after_tool_results(thread, stripped)

        slash = self._slash_response(stripped)
        if slash is not None:
            return slash

        if not _CODING_HINTS.search(stripped):
            thread.scripted = False
            return (
                "This is **museai-acp** running against its offline mock upstream, "
                "so there is no language model behind me.\n\n"
                "Ask me to run something to rehearse the bash approval prompt."
            )

        thread.scripted = True
        return "Running one command:\n\n" + _DEMO_CALL

    def _after_tool_results(self, _thread: _Thread, results: str) -> str:
        if "denied" in results.lower():
            return "Understood, you denied the command, so nothing was run."
        if "[ERROR]" in results:
            return "The command failed:\n\n" + _first_lines(results, 12)
        return "Done. The command ran. No muse.ai quota was used."

    @staticmethod
    def _slash_response(text: str) -> str | None:
        lowered = text.lower()
        if lowered.startswith("/help"):
            return (
                "**museai-acp (mock)**\n\n"
                "- `/mode local_coding|cloud_muse` — switch operating mode\n"
                "- `/status` — mode, approval policy, warm pool, login state\n"
                "- `/clear-pool` — drop warm threads\n"
                "- `/help` — this message"
            )
        if lowered.startswith("/status"):
            return (
                "**status (mock)**\n\n"
                "- upstream: mock (offline)\n"
                "- authentication: not required\n"
                "- warm pool: see the adapter's own `/status` output"
            )
        return None


def _first_lines(text: str, count: int) -> str:
    lines = text.splitlines()
    head = "\n".join(lines[:count])
    return head + ("\n..." if len(lines) > count else "")
