"""ACP v1 server for museai-acp.

Implements the agent side of the Agent Client Protocol over stdio, using the
official ``agent-client-protocol`` SDK for transport and framing, and adding:

  * session lifecycle mapped onto warm-pooled muse.ai threads;
  * two modes (``local_coding`` / ``cloud_muse``) and three approval policies;
  * the upstream-stream <-> local-tool loop, with per-turn command budget;
  * cancellation that unwinds both the upstream poll and any child process;
  * slash commands surfaced as ``available_commands_update``.

stdout purity is the SDK's job: it owns the JSON-RPC writer. Every log line in
this package goes to stderr, so the client's stdout stays parseable.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import re
import threading
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from urllib.parse import unquote

import acp
from acp import RequestError
from acp.interfaces import Agent, Client

from . import __version__
from .compaction import (
    MAX_COMPACTIONS_PER_TURN,
    MIN_SUMMARY_CHARS,
    clamp_utf8,
    clean_summary,
    fallback_summary,
    fit_results_to_bytes,
    handoff_message,
    restored_summary,
    truncate_tool_result,
)
from .config import Config
from .images import (
    Image,
    ImageError,
    add_source,
    decode_block,
    match_mentions,
    prepare,
    take_rex_pastes,
)
from .parser import TextEvent, ToolCall, ToolCallParser, ToolParseError, parse_all
from .prompts import (
    APPROVAL_ASK_DESCRIPTION,
    APPROVAL_AUTO_DESCRIPTION,
    APPROVAL_READ_ONLY_DESCRIPTION,
    CLOUD_MUSE_MODE_DESCRIPTION,
    LOCAL_CODING_MODE_DESCRIPTION,
    build_system_prompt,
    handoff_summary_request,
    tool_result_message,
)
from .security import ApprovalMode, global_env_mutation_reason
from .session_store import SessionStore, bounded_text, is_command
from .thread_pool import WarmThreadPool
from .tools import TOOL_NAME, ToolResult, run_bash, truncate_middle
from .transport import AuthRequired, Cancelled, ReplyChunk, Upstream, UpstreamError
from .widgets import WIDGET_ONLY_NOTE, WidgetFilter, strip_widgets

log = logging.getLogger("museai_acp.server")

MODE_LOCAL = "local_coding"
MODE_CLOUD = "cloud_muse"
MODES = (MODE_LOCAL, MODE_CLOUD)

CONFIG_APPROVAL = "approval_mode"

SLASH_COMMANDS = [
    ("sessions", "List recently saved sessions for this directory"),
    ("mode", "Switch mode: /mode local_coding | cloud_muse"),
    ("status", "Show mode, approval policy, warm pool and login state"),
    ("compact", "Compact context now, keeping a handoff summary on a fresh thread"),
    ("clear", "Clear context and switch to a fresh thread"),
    ("clear-pool", "Delete warm threads and rebuild the pool"),
    ("help", "List available slash commands"),
]

# --------------------------------------------------------------------------- #
# session state
# --------------------------------------------------------------------------- #


@dataclass(slots=True)
class Session:
    """One ACP session, backed by one muse.ai thread."""

    session_id: str
    cwd: str
    thread_id: str
    mode: str = MODE_LOCAL
    approval: ApprovalMode = ApprovalMode.ASK
    warm: bool = False
    applied_mode: str | None = None
    applied_approval: ApprovalMode | None = None

    thread_chars: int = 0
    compactions: int = 0
    turn_compactions: int = 0
    context_handoff: str = ""
    first_user_request: str = ""
    latest_user_request: str = ""
    recent_calls: list[str] = field(default_factory=list)
    transcript: list[dict] = field(default_factory=list)
    logged: int = 0  # transcript entries already in the session log
    turn_visible: str = ""
    turn_logged: int = 0  # characters of turn_visible already in the transcript
    summary: str = ""

    # per-turn state
    cancel: asyncio.Event = field(default_factory=asyncio.Event)
    busy: bool = False

    def reset_turn(self) -> None:
        self.cancel = asyncio.Event()
        self.busy = False
        self.turn_compactions = 0
        self.turn_visible = ""
        self.turn_logged = 0


# --------------------------------------------------------------------------- #
# the agent
# --------------------------------------------------------------------------- #


class MuseAIAgent(Agent):
    """ACP agent implementation."""

    def __init__(self, config: Config, upstream: Upstream,
                 pool: WarmThreadPool | None = None) -> None:
        self._config = config
        self._upstream = upstream
        self._pool = pool
        self._conn: Client | None = None
        self._sessions: dict[str, Session] = {}
        self._owned_threads: set[str] = set()
        self._closed = False
        self._background: set[asyncio.Task] = set()
        self._store = SessionStore(config.state_dir, enabled=config.persist_sessions)

    # -- plumbing -----------------------------------------------------------

    def on_connect(self, conn: Client) -> None:
        self._conn = conn
        log.info("client connected")

    def _require_conn(self) -> Client:
        if self._conn is None:
            raise RequestError.internal_error({"detail": "no client connection"})
        return self._conn

    def _spawn(self, coro, *, name: str) -> None:
        task = asyncio.create_task(coro, name=name)
        self._background.add(task)
        task.add_done_callback(self._background.discard)

    async def _update(self, session_id: str, update) -> None:
        """Push a session/update notification, swallowing teardown races."""
        try:
            await self._require_conn().session_update(session_id=session_id, update=update)
        except Exception as exc:  # noqa: BLE001 - the client may be gone
            log.debug("session_update failed for %s: %s", session_id, exc)

    async def _chunk(self, session_id: str, text: str) -> None:
        if not text:
            return
        session = self._sessions.get(session_id)
        if session is not None and session.busy:
            session.turn_visible += text
        await self._update(
            session_id,
            acp.schema.AgentMessageChunk(
                content=acp.schema.TextContentBlock(type="text", text=text)
            ),
        )

    # -- capabilities -------------------------------------------------------

    def _config_options(self, approval: ApprovalMode) -> list:
        return [
            acp.schema.SessionConfigOptionSelect(
                id=CONFIG_APPROVAL,
                name="Approval",
                type="select",
                description="How privileged operations are approved.",
                current_value=approval.value,
                options=[
                    acp.schema.SessionConfigSelectOption(
                        value=ApprovalMode.ASK.value,
                        name="Ask",
                        description=APPROVAL_ASK_DESCRIPTION,
                    ),
                    acp.schema.SessionConfigSelectOption(
                        value=ApprovalMode.READ_ONLY.value,
                        name="Read only",
                        description=APPROVAL_READ_ONLY_DESCRIPTION,
                    ),
                    acp.schema.SessionConfigSelectOption(
                        value=ApprovalMode.AUTO.value,
                        name="Auto",
                        description=APPROVAL_AUTO_DESCRIPTION,
                    ),
                ],
            )
        ]

    def _mode_state(self, mode: str) -> acp.schema.SessionModeState:
        return acp.schema.SessionModeState(
            current_mode_id=mode,
            available_modes=[
                acp.schema.SessionMode(
                    id=MODE_LOCAL,
                    name="Local coding",
                    description=LOCAL_CODING_MODE_DESCRIPTION,
                ),
                acp.schema.SessionMode(
                    id=MODE_CLOUD,
                    name="Cloud Muse",
                    description=CLOUD_MUSE_MODE_DESCRIPTION,
                ),
            ],
        )

    # -- initialize ---------------------------------------------------------

    async def initialize(self, protocol_version: int,
                         client_capabilities=None, client_info=None,
                         **kwargs) -> acp.InitializeResponse:
        log.info(
            "initialize: client protocol=%s client=%s",
            protocol_version,
            getattr(client_info, "name", None) if client_info else None,
        )
        return acp.InitializeResponse(
            protocol_version=acp.PROTOCOL_VERSION,
            agent_capabilities=acp.schema.AgentCapabilities(
                load_session=self._store.enabled,
                session_capabilities=acp.schema.SessionCapabilities(
                    close=acp.schema.SessionCloseCapabilities(),
                    list=acp.schema.SessionListCapabilities() if self._store.enabled else None,
                ),
                prompt_capabilities=acp.schema.PromptCapabilities(
                    image=True, audio=False, embedded_context=True
                ),
            ),
            agent_info=acp.schema.Implementation(
                name="museai-acp",
                title="museai-acp (muse.ai ACP adapter)",
                version=__version__,
            ),
            auth_methods=[
                acp.schema.AuthMethodAgent(
                    id="muse-cli",
                    name="muse-cli login",
                    description=(
                        "Reuse the login state from `muse-cli`. Run "
                        "`museai-acp login` in a terminal first."
                    ),
                )
            ],
        )

    async def authenticate(self, method_id: str, **kwargs):
        status = await self._upstream.status()
        if status.authenticated:
            return acp.AuthenticateResponse()
        raise RequestError.auth_required(
            {"detail": status.detail, "hint": "run `museai-acp login`"}
        )

    async def auth_status(self, **kwargs):
        status = await self._upstream.status()
        return acp.schema.AuthStatusResponse(
            state="authenticated" if status.authenticated else "unauthenticated"
        )

    # -- session lifecycle --------------------------------------------------

    def _validate_cwd(self, cwd: str) -> str:
        if not cwd:
            raise RequestError.invalid_params({"detail": "cwd is required"})

        resolved_cwd = os.path.realpath(cwd)
        if not os.path.isabs(cwd):
            raise RequestError.invalid_params(
                {"detail": f"cwd must be an absolute path, got {cwd!r}"}
            )
        if not os.path.isdir(resolved_cwd):
            raise RequestError.invalid_params(
                {"detail": f"cwd is not a directory: {resolved_cwd}"}
            )
        return resolved_cwd

    async def new_session(self, cwd: str, mcp_servers=None, **kwargs) -> acp.NewSessionResponse:
        resolved_cwd = self._validate_cwd(cwd)

        mode = self._config.default_mode if self._config.default_mode in MODES else MODE_LOCAL
        approval = ApprovalMode.parse(self._config.default_approval_mode)

        thread_id, warm = await self._acquire_thread()

        session_id = str(uuid.uuid4())
        session = Session(
            session_id=session_id,
            cwd=resolved_cwd,
            thread_id=thread_id,
            mode=mode,
            approval=approval,
            warm=warm,
        )
        await self._open_session(session, mcp_servers)
        return acp.NewSessionResponse(
            session_id=session_id,
            modes=self._mode_state(mode),
            config_options=self._config_options(approval),
        )

    async def _open_session(self, session: Session, mcp_servers) -> None:
        session_id = session.session_id
        if mcp_servers:
            log.info("ignoring %d MCP server(s): bash is the only local tool", len(mcp_servers))
        self._owned_threads.add(session.thread_id)
        self._sessions[session_id] = session
        log.info(
            "session/new id=%s mode=%s approval=%s cwd=%s thread=%s warm=%s",
            session_id, session.mode, session.approval.value, session.cwd,
            session.thread_id, session.warm,
        )

        # Push slash commands so the client can show them.
        self._spawn(
            self._update(
                session_id,
                acp.schema.AvailableCommandsUpdate(
                    available_commands=[
                        acp.schema.AvailableCommand(name=name, description=description)
                        for name, description in SLASH_COMMANDS
                    ]
                ),
            ),
            name="commands-update",
        )

    def _save_session(self, session: Session) -> None:
        """Bring the session log up to date, including text already shown to the user."""
        text = session.turn_visible[session.turn_logged:]
        if text.strip():
            session.transcript.append({"role": "assistant", "text": text.strip()})
        session.turn_logged = len(session.turn_visible)
        if self._store.append(
            session.session_id, session.cwd, session.transcript[session.logged:],
            {"mode": session.mode, "approval": session.approval.value, "summary": session.summary},
        ):
            session.logged = len(session.transcript)

    async def list_sessions(self, cwd: str | None = None, cursor: str | None = None,
                            **kwargs):
        if not self._store.enabled:
            raise RequestError.invalid_params({"detail": "session persistence is disabled"})
        try:
            offset = int(cursor) if cursor is not None else 0
            if offset < 0:
                raise ValueError()
        except (ValueError, TypeError) as exc:
            raise RequestError.invalid_params({"detail": "invalid session cursor"}) from exc
        records = self._store.list(cwd)
        return acp.schema.ListSessionsResponse(
            sessions=[acp.schema.SessionInfo(
                session_id=r["session_id"], cwd=r["cwd"], title=r["title"],
                updated_at=datetime.fromtimestamp(r["updated_at"], UTC).isoformat(),
            ) for r in records[offset:offset + 50]],
            next_cursor=str(offset + 50) if offset + 50 < len(records) else None,
        )

    async def load_session(self, cwd: str, session_id: str, mcp_servers=None, **kwargs):
        if not self._store.enabled:
            raise RequestError.invalid_params({"detail": "session persistence is disabled"})
        resolved_cwd = self._validate_cwd(cwd)
        session = self._sessions.get(session_id)
        approval_reset = False
        if session is not None and session.busy:
            raise RequestError.invalid_params({"detail": "session is busy"})
        if session is None:
            record = self._store.load(session_id)
            if record is None:
                raise RequestError.invalid_params({"detail": f"unknown session {session_id}"})
            thread_id, warm = await self._acquire_thread()
            session = Session(
                session_id=session_id, cwd=resolved_cwd, thread_id=thread_id, warm=warm,
                mode=record["mode"] if record["mode"] in MODES else MODE_LOCAL,
                approval=ApprovalMode.parse(record["approval"] or "ask"),
                summary=record["summary"], transcript=record["entries"],
                logged=len(record["entries"]),
            )
            # Only what followed the last /clear is context; the rest is history.
            context = session.transcript
            for index, entry in enumerate(context):
                if entry["role"] == "user" and entry["text"].split()[:1] == ["/clear"]:
                    context = session.transcript[index + 1:]
            asked = [e["text"] for e in context if e["role"] == "user" and not is_command(e["text"])]
            if asked:
                session.first_user_request, session.latest_user_request = asked[0], asked[-1]
            session.recent_calls = [_call_line(e["name"], e["input"])
                                    for e in context if e["role"] == "call"][-8:]
            default_approval = ApprovalMode.parse(self._config.default_approval_mode)
            if session.approval is ApprovalMode.AUTO and default_approval is not ApprovalMode.AUTO:
                session.approval = default_approval
                approval_reset = True
            if asked:
                session.context_handoff = handoff_message(restored_summary(
                    session.summary, context, session.first_user_request,
                    session.latest_user_request, session.recent_calls))
            await self._open_session(session, mcp_servers)
        else:
            session.cwd = resolved_cwd
            session.applied_mode = None
        for entry in session.transcript:
            await self._update(session_id, _replay_update(entry))
        if approval_reset:
            await self._chunk(session_id, "恢复会话时，审批模式已重置为配置默认值 "
                              f"`{session.approval.value}`。可在客户端审批设置中重新选择 `auto`。")
        self._save_session(session)
        return acp.schema.LoadSessionResponse(
            modes=self._mode_state(session.mode), config_options=self._config_options(session.approval))

    async def _acquire_thread(self) -> tuple[str, bool]:
        """Take a warm thread when available, else create one now."""
        if self._pool is not None:
            pooled = await self._pool.acquire()
            if pooled is not None:
                return pooled.thread_id, True

        try:
            thread_id = await self._upstream.create_thread(
                f"museai-acp {_short_time()}"
            )
        except AuthRequired as exc:
            raise RequestError.auth_required(
                {"detail": str(exc), "hint": exc.hint}
            ) from exc
        except UpstreamError as exc:
            raise RequestError.internal_error({"detail": str(exc)}) from exc

        if self._pool is not None:
            self._pool.register_external(thread_id)
        return thread_id, False

    async def close_session(self, session_id: str, **kwargs):
        session = self._sessions.pop(session_id, None)
        if session is None:
            return

        session.cancel.set()
        self._save_session(session)
        log.info("session/close id=%s thread=%s", session_id, session.thread_id)

        # Delete the scratch thread in the background: the client should not
        # wait on an upstream round trip just to close a session.
        self._spawn(self._cleanup_thread(session.thread_id), name=f"cleanup-{session_id}")
        return

    async def _cleanup_thread(self, session: Session | str) -> None:
        thread_id = session.thread_id if isinstance(session, Session) else session
        try:
            if self._pool is not None:
                deleted = await self._pool.release(thread_id, delete=True)
            else:
                deleted = await self._upstream.close_thread(thread_id)
            if deleted:
                self._owned_threads.discard(thread_id)
        except Exception as exc:  # noqa: BLE001
            log.warning("thread cleanup failed for %s: %s", thread_id, exc)

    async def cancel(self, session_id: str, **kwargs) -> None:
        session = self._sessions.get(session_id)
        if session is None:
            return
        log.info("session/cancel id=%s", session_id)
        session.cancel.set()

    # -- mode / config ------------------------------------------------------

    async def set_session_mode(self, session_id: str, mode_id: str, **kwargs):
        session = self._sessions.get(session_id)
        if session is None:
            raise RequestError.invalid_params({"detail": f"unknown session {session_id}"})
        if mode_id not in MODES:
            raise RequestError.invalid_params(
                {"detail": f"unknown mode {mode_id!r}; expected one of {list(MODES)}"}
            )
        session.mode = mode_id
        self._save_session(session)
        log.info("session/set_mode id=%s mode=%s", session_id, mode_id)
        await self._update(
            session_id, acp.schema.CurrentModeUpdate(current_mode_id=mode_id)
        )
        return acp.SetSessionModeResponse()

    async def set_config_option(self, config_id: str, session_id: str,
                                value, **kwargs):
        session = self._sessions.get(session_id)
        if session is None:
            raise RequestError.invalid_params({"detail": f"unknown session {session_id}"})
        if config_id != CONFIG_APPROVAL:
            raise RequestError.invalid_params(
                {"detail": f"unknown config option {config_id!r}"}
            )
        normalized = str(value).strip().lower().replace("-", "_")
        if normalized not in {"ask", "read_only", "auto"}:
            raise RequestError.invalid_params({"detail": f"invalid approval_mode: {value!r}"})
        session.approval = ApprovalMode.parse(normalized)
        self._save_session(session)
        log.info(
            "session/set_config_option id=%s approval=%s", session_id, session.approval.value
        )
        options = self._config_options(session.approval)
        await self._update(
            session_id, acp.schema.ConfigOptionUpdate(config_options=options)
        )
        return acp.SetSessionConfigOptionResponse(config_options=options)

    # -- prompt -------------------------------------------------------------

    async def prompt(self, session_id: str, prompt: list, **kwargs) -> acp.PromptResponse:
        session = self._sessions.get(session_id)
        if session is None:
            raise RequestError.invalid_params({"detail": f"unknown session {session_id}"})

        try:
            text, sources = _flatten_prompt(prompt)
            images = tuple(await asyncio.to_thread(prepare, sources))
        except ImageError as exc:
            await self._chunk(session_id, f"Your message was not sent: {exc}.")
            return acp.PromptResponse(stop_reason="end_turn")
        if not text.strip():
            return acp.PromptResponse(stop_reason="end_turn")

        if session.busy:
            raise RequestError.invalid_params(
                {"detail": "a prompt is already running for this session"}
            )

        session.reset_turn()
        session.busy = True
        cancel = session.cancel
        session.transcript.append({"role": "user", "text": text})
        self._save_session(session)

        try:
            slash = await self._maybe_slash(session, text)
            if slash is not None:
                return acp.PromptResponse(stop_reason="end_turn")

            if not session.first_user_request:
                session.first_user_request = text
            session.latest_user_request = text
            if session.mode == MODE_CLOUD:
                await self._run_cloud_turn(session, text, cancel, images)
            else:
                await self._run_local_turn(session, text, cancel, images)
            return acp.PromptResponse(stop_reason="end_turn")

        except (Cancelled, asyncio.CancelledError):
            session.cancel.set()
            log.info("prompt cancelled id=%s", session_id)
            return acp.PromptResponse(stop_reason="cancelled")

        except AuthRequired as exc:
            await self._chunk(
                session_id,
                f"\n\n**Authentication required.** {exc}\n\n{exc.hint}\n",
            )
            raise RequestError.auth_required(
                {"detail": str(exc), "hint": exc.hint}
            ) from exc

        except UpstreamError as exc:
            log.warning("upstream error id=%s: %s", session_id, exc)
            await self._chunk(
                session_id,
                f"\n\n**muse.ai error.** {exc}\n\n"
                "This adapter will not retry automatically: a personal account is "
                "at stake, so a repeated failure stops here instead of burning quota.\n",
            )
            return acp.PromptResponse(stop_reason="end_turn")

        finally:
            session.busy = False
            self._save_session(session)

    # -- turn implementations ----------------------------------------------

    async def _replace_thread(self, session: Session) -> None:
        """轮换具有明确所有权的线程；获取期间取消时仍接收并保留新线程。"""
        if session.cancel.is_set():
            raise Cancelled()
        acquisition = asyncio.create_task(self._acquire_thread())
        while True:
            try:
                thread_id, warm = await asyncio.shield(acquisition)
                break
            except asyncio.CancelledError:
                session.cancel.set()
                if acquisition.cancelled():
                    raise Cancelled() from None
        old_thread = session.thread_id
        self._owned_threads.add(thread_id)
        session.thread_id = thread_id
        session.warm = warm
        session.thread_chars = 0
        session.applied_mode = None
        session.applied_approval = None
        self._spawn(self._cleanup_thread(old_thread), name=f"cleanup-{old_thread}")
        # close_session 或 aclose 可能在获取新线程期间已移除会话。
        if self._closed or session.session_id not in self._sessions:
            self._spawn(self._cleanup_thread(thread_id), name=f"cleanup-{thread_id}")

    async def _compact(self, session: Session, reason: str) -> None:
        """隐藏摘要请求，轮换线程，并将交接暂存到下一条真实消息。"""
        if session.cancel.is_set():
            raise Cancelled()
        before = session.thread_chars
        request = session.context_handoff + handoff_summary_request()
        received = 0

        def on_summary_chunk(chunk: ReplyChunk) -> None:
            nonlocal received
            received += len(chunk.text)
            session.thread_chars += len(chunk.text)

        session.thread_chars += len(request)
        try:
            result = await asyncio.wait_for(
                self._upstream.send(session.thread_id, request,
                                    on_chunk=on_summary_chunk, cancel=session.cancel),
                timeout=self._config.reply_poll_timeout_sec,
            )
            session.thread_chars += max(0, len(result.text) - received)
            summary = clean_summary(result.text)
        except (Cancelled, asyncio.CancelledError):
            raise
        except Exception as exc:
            if session.cancel.is_set():
                raise Cancelled() from exc
            log.warning("handoff summary failed (%s): %s", reason, exc)
            summary = ""
        if session.cancel.is_set():
            raise Cancelled()
        if len(summary) < MIN_SUMMARY_CHARS:
            summary = fallback_summary(
                session.first_user_request, session.latest_user_request,
                session.recent_calls,
                session.context_handoff,
            )
        await self._replace_thread(session)
        session.context_handoff = handoff_message(summary)
        session.summary = summary
        self._save_session(session)
        session.compactions += 1
        session.turn_compactions += 1
        if session.cancel.is_set():
            raise Cancelled()
        await self._chunk(
            session.session_id,
            f"\n\n_(Context compacted: ~{before} chars → {len(summary)}-char summary; "
            "continuing on a fresh thread.)_\n",
        )

    async def _maybe_compact(self, session: Session, pending: str) -> None:
        threshold = self._config.compact_threshold_chars
        if not threshold or session.thread_chars + len(pending) <= threshold:
            return
        if session.thread_chars < threshold // 2:
            # The thread is still short; a big pending message alone is handled by the
            # per-message size limits, and rotating now would only discard context.
            return
        if session.turn_compactions >= MAX_COMPACTIONS_PER_TURN:
            log.warning("per-turn compaction limit reached for %s; continuing", session.session_id)
            return
        # 每个安全点只检查一次，新线程上的大消息不重复触发轮换。
        await self._compact(session, "automatic")

    async def _run_cloud_turn(self, session: Session, text: str, cancel: asyncio.Event,
                              images: tuple[Image, ...] = ()) -> None:
        """Pass the turn straight through to the muse.ai cloud agent.

        No parser here: in cloud mode local tool tags are not part of the
        contract, and the upstream text should reach the user verbatim,
        including any ``<muse_tool>`` it might emit (reported below as an error
        rather than silently executed).
        """
        await self._maybe_compact(session, text)
        reply, _calls, _plain = await self._send_upstream(
            session, text, cancel, parse_tools=False, images=images
        )
        if not reply.strip():
            await self._chunk(session.session_id, "(muse.ai returned an empty reply)")
            return
        if "<muse_tool" in reply:
            await self._chunk(
                session.session_id,
                "\n\n_Note: local tool tags are not executed in `cloud_muse` mode. "
                "Switch to `/mode local_coding` if you want them run on this machine._\n",
            )
            return
        tail = self._cloud_file_hint(reply)
        if tail:
            await self._chunk(session.session_id, tail)

    @staticmethod
    def _cloud_file_hint(reply: str) -> str:
        """Point out files the cloud agent produced, if it referenced any."""
        if "sandbox://" not in reply and "/media/raw/" not in reply:
            return ""
        return (
            "\n\n---\n_Files produced in the muse.ai cloud sandbox are linked "
            "above. Download them in the browser, or switch to `local_coding` mode "
            "if you need work done on this machine._\n"
        )

    async def _run_local_turn(self, session: Session, text: str, cancel: asyncio.Event,
                              images: tuple[Image, ...] = ()) -> None:
        """Send the message, run any bash calls, and repeat until there are none."""
        pending = text
        rounds = steps = 0
        while True:
            if cancel.is_set():
                raise Cancelled()
            await self._maybe_compact(session, pending)
            reply, calls, _plain = await self._send_upstream(
                session, pending, cancel, parse_tools=True, images=images)
            images = ()  # they belong to the first message only
            if cancel.is_set():
                raise Cancelled()
            if not calls:
                if not session.turn_visible and not reply.strip():
                    await self._chunk(session.session_id, "(muse.ai returned an empty reply)")
                return

            # muse.ai can publish the same call twice (commentary and its restatement).
            unique: dict[str, ToolCall] = {}
            for call in calls:
                key = json.dumps([call.name, call.arguments, call.notes], sort_keys=True)
                unique.setdefault(key, call)
            calls = list(unique.values())

            skipped = len(calls) - self._config.max_calls_per_round
            calls = calls[:self._config.max_calls_per_round]
            if (rounds >= self._config.max_tool_rounds
                    or steps + len(calls) > self._config.max_tool_steps):
                await self._chunk(
                    session.session_id,
                    "\n\n_Stopped: this turn reached its command budget. "
                    "Send a follow-up message to continue._\n",
                )
                return
            rounds += 1
            steps += len(calls)

            results = await self._execute_calls(session, calls)
            if cancel.is_set():
                raise Cancelled()
            if skipped > 0:
                results.append(f"[ERROR] {skipped} more call(s) were not run: too many at once.")
            pending = tool_result_message(fit_results_to_bytes([
                truncate_tool_result(result, self._config.max_tool_result_chars)
                for result in results
            ], self._config.max_tool_batch_bytes))

    async def _send_upstream(self, session: Session, text: str,
                             cancel: asyncio.Event, *,
                             parse_tools: bool = False,
                             images: tuple[Image, ...] = (),
                             ) -> tuple[str, list[ToolCall], str]:
        """Send one message and stream the reply into the client.

        When ``parse_tools`` is set, the upstream text is pushed through
        :class:`ToolCallParser` *before* anything reaches the client. That is
        what keeps a half-written ``<muse_tool`` out of the chat body: the
        parser holds back any suffix that could still become a tag, and only
        releases text it is sure about.

        Returns ``(full_reply, tool_calls, visible_text)``.
        """
        parser = ToolCallParser() if parse_tools else None
        calls: list[ToolCall] = []
        plain: list[str] = []
        streamed_any = False
        received_chars = 0
        chunk_queue: asyncio.Queue[str | None] = asyncio.Queue()

        async def _drain_chunks() -> None:
            while (piece := await chunk_queue.get()) is not None:
                await self._chunk(session.session_id, piece)

        drain_task = asyncio.create_task(_drain_chunks())
        widgets = WidgetFilter()

        def show(piece: str) -> None:
            if not piece:
                return
            plain.append(piece)
            chunk_queue.put_nowait(piece)

        def emit_text(piece: str) -> None:
            show(widgets.feed(piece))

        def emit_events(events) -> None:
            for event in events:
                if isinstance(event, TextEvent):
                    if event.text:
                        emit_text(event.text)
                elif isinstance(event, ToolCall):
                    calls.append(event)
                elif isinstance(event, ToolParseError):
                    calls.append(ToolCall(
                        name=event.name or "unknown", arguments={},
                        raw_body=event.raw_body, repaired=False,
                        notes=[f"PARSE_ERROR: {event.message}"],
                    ))

        def on_chunk(chunk: ReplyChunk) -> None:
            nonlocal streamed_any, received_chars
            if not chunk.text:
                return
            streamed_any = True
            received_chars += len(chunk.text)
            session.thread_chars += len(chunk.text)
            if parser is None:
                emit_text(chunk.text)
            else:
                emit_events(parser.feed(chunk.text))

        try:
            if cancel.is_set():
                raise Cancelled()
            text = session.context_handoff + text
            prompt_text = self._with_system_context(session, text)
            limit = self._config.max_upstream_message_bytes
            if len(prompt_text.encode("utf-8")) > limit:
                # Hard transport limit (Noise frames are <= 65535 bytes): shrink the
                # variable part rather than fail the whole turn.
                prefix = prompt_text[: len(prompt_text) - len(text)]
                log.warning("upstream message exceeds %d bytes; truncating", limit)
                prompt_text = prefix + clamp_utf8(
                    text, max(1024, limit - len(prefix.encode("utf-8"))),
                    "\n[truncated by the adapter to fit the muse.ai message size limit]",
                )
            session.context_handoff = ""
            session.thread_chars += len(prompt_text)
            for attempt in range(4):
                try:
                    if cancel.is_set():
                        raise Cancelled()
                    result = await self._upstream.send(
                        session.thread_id, prompt_text, on_chunk=on_chunk, cancel=cancel,
                        **({"images": images} if images else {}),
                    )
                    break
                except UpstreamError as exc:
                    if cancel.is_set():
                        raise Cancelled() from exc
                    if isinstance(exc, (AuthRequired, Cancelled)) or not exc.retryable or attempt == 3:
                        raise
                    await self._chunk(
                        session.session_id,
                        f"_(muse.ai connection hiccup, retrying {attempt + 1}/3…)_\n",
                    )
                    try:
                        await asyncio.wait_for(cancel.wait(), timeout=(1, 3, 8)[attempt])
                    except TimeoutError:
                        continue
                    raise Cancelled() from exc
            session.thread_chars += max(0, len(result.text) - received_chars)
            if parser is not None:
                emit_events(parser.flush())
                if getattr(result, "rewritten", False):
                    final_events = parse_all(result.text)
                    recover_calls = not calls
                    recover_text = not plain
                    emit_events([
                        event for event in final_events
                        if (isinstance(event, TextEvent) and recover_text)
                        or (isinstance(event, (ToolCall, ToolParseError)) and recover_calls)
                    ])
            elif getattr(result, "rewritten", False) and not streamed_any:
                emit_text(result.text)
            show(widgets.flush())
            reply = strip_widgets(result.text)
            if reply != result.text and not reply.strip() and not calls:
                reply = WIDGET_ONLY_NOTE
                show(reply)
        finally:
            chunk_queue.put_nowait(None)
            await drain_task

        return reply, calls, "".join(plain)

    def _with_system_context(self, session: Session, text: str) -> str:
        """Prefix the rules on a new thread and whenever mode or approval changes."""
        current = (session.mode, session.approval)
        previous = (session.applied_mode, session.applied_approval)
        if current == previous:
            return text
        prompt = build_system_prompt(session.mode, session.approval.value)
        if session.applied_mode is not None:
            prompt = "[System update] These rules replace the earlier ones.\n\n" + prompt
        session.applied_mode, session.applied_approval = current
        return f"{prompt}\n\n---\n\nUser request:\n{text}"

    async def _execute_calls(self, session: Session,
                             calls: list[ToolCall]) -> list[str]:
        """Run the parsed calls in order, each behind its own approval gate."""
        results: list[str] = []
        for call in calls:
            session.recent_calls.append(_call_line(call.name, call.arguments))
            del session.recent_calls[:-8]
            self._save_session(session)  # the text before the call
            call_id = f"toolu_{uuid.uuid4().hex[:24]}"
            session.transcript.append(
                {"role": "call", "id": call_id, "name": call.name, "input": call.arguments})
            self._save_session(session)
            result = await self._execute_one(session, call)
            session.transcript.append({"role": "result", "id": call_id, "text": result,
                                       "ok": not result.startswith("[ERROR]")})
            self._save_session(session)
            results.append(result)
            if session.cancel.is_set():
                break
        return results

    async def _execute_one(self, session: Session, call: ToolCall) -> str:
        execution = asyncio.create_task(
            self._execute_one_inner(session, call),
            name=f"tool-{session.session_id}",
        )
        task_cancelled = False

        while True:
            try:
                result = await asyncio.shield(execution)
                break
            except asyncio.CancelledError:
                session.cancel.set()
                task_cancelled = True
                if execution.cancelled():
                    raise Cancelled() from None

        if task_cancelled:
            raise Cancelled()

        return result

    async def _execute_one_inner(self, session: Session, call: ToolCall) -> str:
        # A parser-level failure: tell the model how to fix it, run nothing.
        if any(note.startswith("PARSE_ERROR:") for note in call.notes):
            message = "; ".join(note.split("PARSE_ERROR: ", 1)[-1] for note in call.notes)
            await self._chunk(
                session.session_id,
                f"\n\n_Could not read the tool call: {message}_\n",
            )
            return f"[ERROR] {message}"

        if call.name != TOOL_NAME:
            return f"[ERROR] unknown tool {call.name!r}. The only tool is {TOOL_NAME}."
        command = call.arguments.get("command")
        if not isinstance(command, str) or not command.strip():
            return '[ERROR] Expected {"command": "..."}'

        tool_call_id = f"call-{uuid.uuid4().hex[:12]}"
        label, kind = _describe_call(call)

        # 1. announce the call
        await self._update(
            session.session_id,
            acp.schema.ToolCallStart(
                tool_call_id=tool_call_id,
                title=label,
                name=call.name,
                kind=kind,
                status="pending",
                raw_input=call.arguments,
            ),
        )

        # 2. gate it
        try:
            approved, denial_reason = await self._gate(
                session, call, tool_call_id
            )
        except Cancelled:
            session.cancel.set()
            approved = False
            denial_reason = "Cancelled by user."
        if not approved:
            await self._update(
                session.session_id,
                acp.schema.ToolCallProgress(
                    tool_call_id=tool_call_id,
                    status="failed",
                    content=[
                        acp.schema.ContentToolCallContent(
                            type="content",
                            content=acp.schema.TextContentBlock(
                                type="text", text=f"Not run: {denial_reason}"
                            ),
                        )
                    ],
                ),
            )
            await self._chunk(
                session.session_id, f"\n\n_Skipped `{call.name}`: {denial_reason}_\n"
            )
            return f"[ERROR] {call.name} was not run: {denial_reason}"

        # 3. run it
        await self._update(
            session.session_id,
            acp.schema.ToolCallProgress(tool_call_id=tool_call_id, status="in_progress"),
        )

        cancel_flag = threading.Event()
        cancel = session.cancel
        if cancel.is_set():
            cancel_flag.set()

        async def watch_cancel() -> None:
            await cancel.wait()
            cancel_flag.set()

        loop = asyncio.get_running_loop()
        progress_queue: asyncio.Queue[str | None] = asyncio.Queue()
        progress_closed = False

        def enqueue_output(snapshot: str) -> None:
            if not progress_closed:
                progress_queue.put_nowait(snapshot)

        def on_output(snapshot: str) -> None:
            loop.call_soon_threadsafe(enqueue_output, snapshot)

        async def drain_progress() -> None:
            while True:
                snapshot = await progress_queue.get()
                if snapshot is None:
                    return
                await self._update(
                    session.session_id,
                    acp.schema.ToolCallProgress(
                        tool_call_id=tool_call_id,
                        status="in_progress",
                        content=[
                            acp.schema.ContentToolCallContent(
                                type="content",
                                content=acp.schema.TextContentBlock(
                                    type="text", text=snapshot
                                ),
                            )
                        ],
                    ),
                )

        progress_task = asyncio.create_task(drain_progress())
        watcher = asyncio.create_task(watch_cancel())
        try:
            result = await loop.run_in_executor(
                None,
                lambda: run_bash(
                    session.cwd, command, call.arguments.get("timeout_sec"),
                    config=self._config, cancel_event=cancel_flag, on_output=on_output,
                ),
            )
        except (TypeError, ValueError) as exc:
            result = ToolResult(False, f"invalid arguments: {exc}")
        except Cancelled:
            cancel.set()
            result = ToolResult(
                False,
                "Cancelled by user.",
                meta={"cancelled": True},
            )
        finally:
            try:
                cancel_flag.set()
                watcher.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await watcher
            finally:
                barrier = loop.create_future()

                def finish_progress() -> None:
                    nonlocal progress_closed
                    progress_closed = True
                    progress_queue.put_nowait(None)
                    barrier.set_result(None)

                loop.call_soon_threadsafe(finish_progress)
                await barrier
                await progress_task

        if cancel.is_set():
            output = "Cancelled by user."
            if result.output and result.output != output:
                output += "\n" + result.output
            result = ToolResult(
                False,
                output,
                meta={**result.meta, "cancelled": True},
            )

        # 4. report
        await self._update(
            session.session_id,
            acp.schema.ToolCallProgress(
                tool_call_id=tool_call_id,
                status="completed" if result.ok else "failed",
                content=_text_content(truncate_middle(result.output, 8000)),
                raw_output={"output": result.output, "ok": result.ok},
            ),
        )

        return result.to_model_text()

    async def _gate(self, session: Session, call: ToolCall,
                    tool_call_id: str) -> tuple[bool, str]:
        """Every command needs the user, except in auto mode."""
        if session.approval is ApprovalMode.READ_ONLY:
            return False, "approval mode is read_only: bash is disabled for this session"
        notice = global_env_mutation_reason(call.arguments["command"])
        if session.approval is ApprovalMode.AUTO and not notice:
            return True, ""
        return await self._ask_permission(session, call, tool_call_id, notice=notice)

    async def _ask_permission(self, session: Session, call: ToolCall,
                              tool_call_id: str, *,
                              notice: str | None = None) -> tuple[bool, str]:
        """Show the full command and wait for the user's answer."""
        label, kind = _describe_call(call)
        text = call.arguments["command"] + "\n\nIf allowed, the output is sent to muse.ai."
        if notice:
            text += f"\nWarning: {notice}"
        try:
            response = await self._require_conn().request_permission(
                session_id=session.session_id,
                tool_call=acp.schema.ToolCallUpdate(
                    tool_call_id=tool_call_id, title=label, kind=kind, status="pending",
                    raw_input=call.arguments, content=_text_content(text),
                ),
                options=[
                    acp.schema.PermissionOption(
                        option_id="allow_once", name="Allow", kind="allow_once"),
                    acp.schema.PermissionOption(
                        option_id="reject_once", name="Deny", kind="reject_once"),
                ],
            )
        except Cancelled:
            return False, "the request was cancelled"
        except Exception as exc:  # noqa: BLE001
            log.warning("request_permission failed: %s", exc)
            return False, f"could not obtain approval ({exc})"

        outcome = getattr(response, "outcome", None)
        if (getattr(outcome, "outcome", None) == "selected"
                and getattr(outcome, "option_id", "") == "allow_once"):
            return True, ""
        return False, "the user denied this call"

    async def _maybe_slash(self, session: Session, text: str) -> bool | None:
        """Handle a slash command. Returns True when it was handled."""
        stripped = text.strip()
        if not is_command(stripped):
            return None

        parts = stripped.split(None, 1)
        command = parts[0].lower().lstrip("/")
        argument = parts[1].strip() if len(parts) > 1 else ""

        if command == "help":
            await self._chunk(session.session_id, _help_text())
            return True

        if command == "status":
            await self._chunk(session.session_id, await self._status_text(session))
            return True

        if command == "sessions":
            records = self._store.list(session.cwd)[:10]
            lines = ["Recently saved sessions in this directory:"]
            lines.extend(f"- {r['session_id']} | {r['title']} | "
                         f"{datetime.fromtimestamp(r['updated_at'], UTC).isoformat()}"
                         for r in records)
            if not records:
                lines.append("- none")
            await self._chunk(session.session_id, "\n".join(lines))
            return True

        if command == "compact":
            await self._compact(session, "manual")
            return True

        if command == "clear":
            await self._replace_thread(session)
            session.context_handoff = ""
            session.recent_calls.clear()
            session.first_user_request = ""
            session.latest_user_request = ""
            session.summary = ""
            if session.cancel.is_set():
                raise Cancelled()
            await self._chunk(session.session_id, "Context cleared; switched to a fresh thread.")
            return True

        if command == "mode":
            target = argument.strip().lower()
            if target not in MODES:
                await self._chunk(
                    session.session_id,
                    f"Usage: `/mode {'|'.join(MODES)}` (current: `{session.mode}`)",
                )
                return True
            session.mode = target
            await self._update(
                session.session_id,
                acp.schema.CurrentModeUpdate(current_mode_id=target),
            )
            await self._chunk(
                session.session_id,
                f"Switched to **{target}**. "
                + ("Muse can now ask to run bash." if target == MODE_LOCAL
                   else "Local tools are disabled; the muse.ai cloud agent handles the work."),
            )
            return True

        if command == "clear-pool":
            if self._pool is None:
                await self._chunk(session.session_id, "Warm pool is disabled.")
                return True
            removed = await self._pool.clear()
            await self._chunk(
                session.session_id,
                f"Cleared {removed} warm thread(s). Pool: {self._pool.stats().describe()}",
            )
            return True

        await self._chunk(
            session.session_id,
            f"Unknown command `/{command}`. Try `/help`.",
        )
        return True

    async def _status_text(self, session: Session) -> str:
        status = await self._upstream.status()
        pool = self._pool.stats().describe() if self._pool else "disabled"
        threshold = self._config.compact_threshold_chars
        context_usage = (
            f"{session.thread_chars} / {threshold} chars "
            f"({session.thread_chars / threshold:.1%})" if threshold
            else f"{session.thread_chars} chars (auto-compact disabled)"
        )
        lines = [
            "**museai-acp status**",
            "",
            f"- version: `{__version__}`",
            f"- mode: `{session.mode}`",
            f"- approval: `{session.approval.value}`",
            f"- thread context: {context_usage}",
            f"- compactions: {session.compactions}",
            f"- limits: rounds={self._config.max_tool_rounds}, "
            f"steps={self._config.max_tool_steps}, "
            f"shell_timeout={self._config.shell_timeout_sec}s",
            f"- warm pool: {pool}",
            f"- upstream: `{self._upstream.name}`",
            f"- authenticated: `{status.authenticated}` — {status.detail}",
            f"- cwd: `{session.cwd}`",
            f"- scratch thread: `{session.thread_id}` (warm start: {session.warm})",
        ]
        if status.vm_id:
            lines.append(f"- vm: `{status.vm_id}`")
        return "\n".join(lines)

    # -- shutdown -----------------------------------------------------------

    async def aclose(self) -> None:
        """Cancel work and delete every thread we own."""
        if self._closed:
            return
        self._closed = True

        for session in list(self._sessions.values()):
            session.cancel.set()
            self._save_session(session)
            self._owned_threads.add(session.thread_id)
        self._sessions.clear()

        tasks = list(self._background)
        cleanup_tasks = [task for task in tasks if task.get_name().startswith("cleanup-")]
        ordinary_tasks = [task for task in tasks if task not in cleanup_tasks]
        for task in ordinary_tasks:
            task.cancel()
        await asyncio.gather(*ordinary_tasks, return_exceptions=True)
        if cleanup_tasks:
            try:
                await asyncio.wait_for(
                    asyncio.gather(*cleanup_tasks, return_exceptions=True), timeout=15.0
                )
            except TimeoutError:
                log.warning("thread cleanup timed out; retrying remaining threads")
        self._background.clear()

        if self._pool is not None:
            pool_owned = set(self._pool.owned_thread_ids())
            await self._pool.aclose()
            self._owned_threads.difference_update(
                pool_owned - set(self._pool.owned_thread_ids())
            )
        for tid in list(self._owned_threads):
            try:
                if await self._upstream.close_thread(tid):
                    self._owned_threads.discard(tid)
            except Exception as exc:  # noqa: BLE001
                log.warning("thread cleanup failed for %s: %s", tid, exc)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #


def _short_time() -> str:
    import time

    return time.strftime("%Y-%m-%d %H:%M:%S")


def _flatten_prompt(prompt: list) -> tuple[str, list[bytes]]:
    """Text and images the user wrote or attached. Links are named, never opened."""
    images: list[bytes] = []
    if isinstance(prompt, str):
        return take_rex_pastes(prompt, images), images
    chunks = []
    blocks = [decode_block(_field(b, "data")) for b in prompt or [] if _field(b, "type") == "image"]
    typed = "\n".join(_field(b, "text") for b in prompt or [] if _field(b, "type") == "text")
    attached, pending = match_mentions(typed, blocks), iter(blocks)
    for block in prompt or []:
        kind = _field(block, "type") or None
        if kind == "text":
            chunks.append(take_rex_pastes(_field(block, "text"), images, attached))
        elif kind == "image":
            known = len(images)
            number = add_source(images, next(pending))
            if number > known:  # otherwise the text already names it
                chunks.append(f"[image {number}]")
        elif kind == "resource":
            resource = _field(block, "resource")
            text, name = _field(resource, "text"), _uri_name(_field(resource, "uri"))
            chunks.append(
                f"[attached: {name}]\n{bounded_text(text, 65536)}\n[end of {name}]" if text
                else f"[attached binary file, not shared: {name}]"
            )
        elif kind == "resource_link":
            name = _field(block, "name") or _field(block, "uri")
            chunks.append(f"[file mentioned, contents not shared: {_uri_name(name)}]")
        else:
            chunks.append(f"[{kind} attachment not supported by this adapter]")
    return "\n\n".join(chunks), images


def _field(value, name: str):
    found = value.get(name) if isinstance(value, dict) else getattr(value, name, None)
    return "" if found is None else found


def _uri_name(uri) -> str:
    """Last path component only, so local folder names are not sent upstream."""
    return re.split(r"[\\/]", unquote(str(uri)).rstrip("/\\"))[-1] or "file"


def _describe_call(call: ToolCall) -> tuple[str, str]:
    """(human title, ACP kind) for a tool call."""
    command = " ".join(str(call.arguments.get("command") or "").split())
    preview = command if len(command) <= 60 else command[:57] + "..."
    return (f"bash: {preview}" if call.name == TOOL_NAME else call.name), "execute"


def _call_line(name: str, arguments: dict) -> str:
    return f"{name}: " + json.dumps(arguments, ensure_ascii=False)[:400]


def _replay_update(entry: dict):
    """The session/update that shows one logged entry again."""
    role = entry["role"]
    if role == "call":
        title, kind = _describe_call(ToolCall(entry["name"], entry["input"], ""))
        return acp.schema.ToolCallStart(
            tool_call_id=entry["id"], title=title, name=entry["name"], kind=kind,
            status="pending", raw_input=entry["input"])
    if role == "result":
        return acp.schema.ToolCallProgress(
            tool_call_id=entry["id"], status="completed" if entry["ok"] else "failed",
            content=_text_content(entry["text"]))
    chunk = acp.schema.UserMessageChunk if role == "user" else acp.schema.AgentMessageChunk
    return chunk(content=acp.schema.TextContentBlock(type="text", text=entry["text"]))


def _text_content(text: str) -> list:
    return [acp.schema.ContentToolCallContent(
        type="content", content=acp.schema.TextContentBlock(type="text", text=text))]


def _help_text() -> str:
    lines = ["museai-acp commands", ""]
    lines.extend(f"- `/{name}`: {description}" for name, description in SLASH_COMMANDS)
    lines.extend([
        "",
        "`local_coding` gives Muse one local tool, bash. `cloud_muse` gives it none.",
        "Approval: `ask` prompts for every command, `read_only` refuses them all, "
        "`auto` runs them without asking.",
    ])
    return "\n".join(lines)


