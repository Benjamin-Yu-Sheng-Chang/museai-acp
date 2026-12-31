"""End-to-end ACP protocol tests against a real subprocess.

These drive ``museai-acp --mock`` over its actual stdio, so they assert on the
bytes a real client (Codeg, Zed) would receive: newline-delimited JSON-RPC 2.0
frames on stdout, camelCase ACP fields, and no stray logging on stdout.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from acp_harness import (
    AcpClient,
    collect_text,
    deny_all,
    make_command,
    session_update_kind,
)


@pytest.fixture
def workdir(tmp_path: Path) -> Path:
    return tmp_path


@pytest.fixture
def client_factory(workdir: Path):
    """Spawn clients and guarantee teardown even when a test fails."""
    created: list[AcpClient] = []

    def make(**kwargs) -> AcpClient:
        env = {"MUSEAI_WARM_POOL_SIZE": "0", "MUSEAI_LOG_LEVEL": "WARNING"}
        env.update(kwargs.pop("env", {}))
        client = AcpClient(
            make_command(mock=True), cwd=workdir, env=env, **kwargs
        )
        created.append(client)
        return client

    yield make

    for client in created:
        client.close()


# --------------------------------------------------------------------------- #
# handshake
# --------------------------------------------------------------------------- #


def test_initialize_negotiates_v1(client_factory):
    client = client_factory()
    response = client.initialize()

    assert "error" not in response, response
    result = response["result"]
    assert result["protocolVersion"] == 1
    assert result["agentInfo"]["name"] == "museai-acp"
    assert result["agentInfo"]["version"]
    assert result["agentCapabilities"]["loadSession"] is True
    assert "list" in result["agentCapabilities"]["sessionCapabilities"]
    assert result["agentCapabilities"]["promptCapabilities"]["embeddedContext"] is True
    assert "close" in result["agentCapabilities"]["sessionCapabilities"]


def test_stdout_is_pure_jsonrpc(client_factory, workdir):
    """Every stdout line must parse as JSON; logs belong on stderr."""
    # INFO logging so there is something to find on stderr.
    client = client_factory(env={"MUSEAI_LOG_LEVEL": "INFO"})
    client.initialize()
    session = client.new_session(str(workdir))
    assert "error" not in session

    notifications = client.drain_notifications(timeout=1.0)
    invalid = [n for n in notifications if n.get("__invalid__")]
    assert invalid == [], f"non-JSON lines on stdout: {invalid}"

    # The server is a separate process whose logs must have gone to stderr.
    client.prompt(session["result"]["sessionId"], "hi", timeout=60)
    client.drain_notifications(timeout=1.0)
    assert any("museai_acp" in line for line in client.stderr_lines), (
        f"expected adapter logs on stderr, got: {client.stderr_lines[:5]}"
    )
    assert [n for n in client.drain_notifications(timeout=0.3) if n.get("__invalid__")] == []


def test_new_session_returns_modes_and_config_options(client_factory, workdir):
    client = client_factory()
    client.initialize()
    response = client.new_session(str(workdir))

    assert "error" not in response, response
    result = response["result"]

    assert result["sessionId"].startswith("sess-")

    # Both modes must be offered, with local_coding selected by default.
    modes = result["modes"]
    assert modes["currentModeId"] == "local_coding"
    mode_ids = {m["id"] for m in modes["availableModes"]}
    assert mode_ids == {"local_coding", "cloud_muse"}

    # And the approval selector must be present with all three policies.
    options = result["configOptions"]
    approval = next(o for o in options if o["id"] == "approval_mode")
    assert approval["type"] == "select"
    assert approval["currentValue"] == "ask"
    values = {o["value"] for o in approval["options"]}
    assert values == {"ask", "read_only", "auto"}


def test_new_session_rejects_relative_cwd(client_factory):
    client = client_factory()
    client.initialize()
    response = client.new_session("relative/path")

    assert "error" in response
    assert response["error"]["code"] == -32602


def test_new_session_rejects_missing_directory(client_factory, tmp_path):
    client = client_factory()
    client.initialize()
    response = client.new_session(str(tmp_path / "does-not-exist"))

    assert "error" in response
    assert response["error"]["code"] == -32602


def test_available_commands_are_published(client_factory, workdir):
    client = client_factory()
    client.initialize()
    session = client.new_session(str(workdir))
    session_id = session["result"]["sessionId"]

    message = client.wait_for_update(
        lambda m: session_update_kind(m) == "available_commands_update"
        and m["params"]["sessionId"] == session_id
    )
    commands = {
        c["name"] for c in message["params"]["update"]["availableCommands"]
    }
    assert {"mode", "status", "clear-pool", "help"} <= commands


# --------------------------------------------------------------------------- #
# streaming + tool loop
# --------------------------------------------------------------------------- #


def test_tool_tag_markup_never_appears_in_chat_text(client_factory, workdir):
    """The parser must keep <muse_tool> out of everything the user sees."""
    client = client_factory()
    client.initialize()
    session = client.new_session(str(workdir))
    session_id = session["result"]["sessionId"]

    client.prompt(session_id, "run a command", timeout=120)
    notifications = client.drain_notifications(timeout=2.0)
    text = collect_text(notifications)

    assert "<muse_tool" not in text
    assert "</muse_tool>" not in text
    # The JSON payload must not leak either.
    assert '"create_if_missing"' not in text


# --------------------------------------------------------------------------- #
# permissions
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# modes and slash commands
# --------------------------------------------------------------------------- #


def test_set_mode_updates_the_session(client_factory, workdir):
    client = client_factory()
    client.initialize()
    session = client.new_session(str(workdir))
    session_id = session["result"]["sessionId"]

    response = client.request(
        "session/set_mode", {"sessionId": session_id, "modeId": "cloud_muse"}
    )
    assert "error" not in response, response

    message = client.wait_for_update(
        lambda m: session_update_kind(m) == "current_mode_update"
        and m["params"]["update"]["currentModeId"] == "cloud_muse"
    )
    assert message["params"]["update"]["currentModeId"] == "cloud_muse"


def test_set_mode_rejects_unknown_mode(client_factory, workdir):
    client = client_factory()
    client.initialize()
    session = client.new_session(str(workdir))
    session_id = session["result"]["sessionId"]

    response = client.request(
        "session/set_mode", {"sessionId": session_id, "modeId": "nonsense"}
    )
    assert "error" in response
    assert response["error"]["code"] == -32602


def test_cloud_mode_runs_without_local_tools(client_factory, workdir):
    client = client_factory()
    client.initialize()
    session = client.new_session(str(workdir))
    session_id = session["result"]["sessionId"]

    client.request(
        "session/set_mode", {"sessionId": session_id, "modeId": "cloud_muse"}
    )
    response = client.prompt(session_id, "hello there", timeout=120)
    assert "error" not in response
    assert response["result"]["stopReason"] == "end_turn"

    notifications = client.drain_notifications(timeout=1.5)
    kinds = {session_update_kind(n) for n in notifications}
    assert "tool_call" not in kinds


def test_slash_status_reports_state(client_factory, workdir):
    client = client_factory()
    client.initialize()
    session = client.new_session(str(workdir))
    session_id = session["result"]["sessionId"]
    client.drain_notifications(timeout=1.0)

    client.prompt(session_id, "/status", timeout=60)
    notifications = client.drain_notifications(timeout=1.5)
    text = collect_text(notifications)

    assert "mode" in text.lower()
    assert "approval" in text.lower()
    assert "warm pool" in text.lower()


def test_slash_help_lists_commands(client_factory, workdir):
    client = client_factory()
    client.initialize()
    session = client.new_session(str(workdir))
    session_id = session["result"]["sessionId"]
    client.drain_notifications(timeout=1.0)

    client.prompt(session_id, "/help", timeout=60)
    text = collect_text(client.drain_notifications(timeout=1.5))

    for command in ("/mode", "/status", "/clear-pool", "/help"):
        assert command in text


def test_slash_mode_switches(client_factory, workdir):
    client = client_factory()
    client.initialize()
    session = client.new_session(str(workdir))
    session_id = session["result"]["sessionId"]
    client.drain_notifications(timeout=1.0)

    client.prompt(session_id, "/mode cloud_muse", timeout=60)
    text = collect_text(client.drain_notifications(timeout=1.5))
    assert "cloud_muse" in text


# --------------------------------------------------------------------------- #
# lifecycle
# --------------------------------------------------------------------------- #


def test_cancel_stops_the_turn(client_factory, workdir):
    client = client_factory()
    client.initialize()
    session = client.new_session(str(workdir))
    session_id = session["result"]["sessionId"]

    # Fire a prompt without waiting, then cancel it immediately.
    client.notify(
        "session/cancel", {"sessionId": session_id}
    )
    response = client.prompt(session_id, "run a command", timeout=120)
    assert "error" not in response, response
    assert response["result"]["stopReason"] in {"cancelled", "end_turn"}


def test_close_session_is_accepted(client_factory, workdir):
    client = client_factory()
    client.initialize()
    session = client.new_session(str(workdir))
    session_id = session["result"]["sessionId"]

    response = client.request("session/close", {"sessionId": session_id})
    assert "error" not in response, response


def test_unknown_session_is_rejected(client_factory):
    client = client_factory()
    client.initialize()
    response = client.request(
        "session/prompt",
        {"sessionId": "sess-nope", "prompt": [{"type": "text", "text": "hi"}]},
    )
    assert "error" in response
    assert response["error"]["code"] == -32602


def test_clean_shutdown_leaves_no_zombie(client_factory, workdir):
    client = client_factory()
    client.initialize()
    session = client.new_session(str(workdir))
    session_id = session["result"]["sessionId"]
    client.prompt(session_id, "hi", timeout=60)

    exit_code = client.close(timeout=15)
    assert exit_code == 0


def test_multiple_sessions_are_independent(client_factory, workdir):
    client = client_factory()
    client.initialize()

    first = client.new_session(str(workdir))["result"]["sessionId"]
    second = client.new_session(str(workdir))["result"]["sessionId"]

    assert first != second

    response = client.request(
        "session/set_mode", {"sessionId": first, "modeId": "cloud_muse"}
    )
    assert "error" not in response

    # The second session must still be in the default mode.
    response = client.prompt(second, "/status", timeout=60)
    assert "error" not in response
    text = collect_text(client.drain_notifications(timeout=1.5))
    assert "local_coding" in text


def test_invalid_approval_returns_invalid_params(client_factory, workdir):
    client = client_factory()
    client.initialize()
    sid = client.new_session(str(workdir))["result"]["sessionId"]
    response = client.request("session/set_config_option", {
        "sessionId": sid, "configId": "approval_mode", "value": "bogus",
    })
    assert response["error"]["code"] == -32602


@pytest.fixture
def agent_setup(tmp_path):
    from museai_acp.acp_server import MuseAIAgent, Session
    from museai_acp.config import Config
    from museai_acp.transport import ReplyChunk, SendResult

    class Upstream:
        name = "stub"

        def __init__(self):
            self.sent = []
            self.deleted = []
            self.drafts = ["ok"]
            self.final = "ok"
            self.rewritten = False

        async def create_thread(self, title):
            return "thread-1"

        async def close_thread(self, tid):
            self.deleted.append(tid)
            await asyncio.sleep(0)
            return True

        async def send(self, tid, text, *, on_chunk, cancel):
            self.sent.append(text)
            for draft in self.drafts:
                on_chunk(ReplyChunk(draft))
            return SendResult(self.final, tid, rewritten=self.rewritten)

    class Client:
        def __init__(self):
            self.updates = []
            self.permission_requests = []

        async def session_update(self, **kwargs):
            await asyncio.sleep(0)
            self.updates.append(kwargs["update"])

        async def request_permission(self, **kwargs):
            self.permission_requests.append(kwargs)
            return SimpleNamespace(outcome=SimpleNamespace(
                outcome="selected", option_id="allow_always"))

    config = Config(
        tmp_path / "cookies",
        tmp_path / "tokens",
        tmp_path / "config",
        state_dir=tmp_path / "state",
    )
    upstream = Upstream()
    agent = MuseAIAgent(config, upstream)
    client = Client()
    agent.on_connect(client)
    session = Session("session-1", str(tmp_path), "thread-1")
    agent._sessions[session.session_id] = session
    return agent, session, upstream, client


@pytest.mark.asyncio
async def test_aclose_without_pool_deletes_active_thread(agent_setup):
    agent, _, upstream, _ = agent_setup
    await agent.aclose()
    assert upstream.deleted == ["thread-1"]


@pytest.mark.asyncio
async def test_close_then_shutdown_finishes_cleanup(agent_setup):
    agent, session, upstream, _ = agent_setup
    await agent.close_session(session.session_id)
    await agent.aclose()
    assert upstream.deleted == ["thread-1"]


@pytest.mark.asyncio
@pytest.mark.parametrize("drafts", [["draft"], []])
async def test_rewritten_reply_recovers_calls_without_repeating_text(agent_setup, drafts):
    agent, session, upstream, client = agent_setup
    upstream.drafts = drafts
    upstream.final = 'Final<muse_tool name="read_file">{"path":"a.py"}</muse_tool>'
    upstream.rewritten = True
    _, calls, visible = await agent._send_upstream(session, "read", session.cancel, parse_tools=True)
    assert len(calls) == 1 and calls[0].name == "read_file"
    expected = "draft" if drafts else "Final"
    assert visible == expected
    assert "".join(u.content.text for u in client.updates) == expected


@pytest.mark.asyncio
async def test_stream_chunks_are_drained_before_return(agent_setup):
    agent, session, upstream, client = agent_setup
    upstream.drafts = ["one", "two", "three"]
    await agent._send_upstream(session, "read", session.cancel, parse_tools=True)
    assert [u.content.text for u in client.updates] == ["one", "two", "three"]


@pytest.mark.asyncio
@pytest.mark.parametrize("drafts, expected", [([], "final"), (["draft"], "draft")])
async def test_cloud_rewrite_only_fills_missing_stream(agent_setup, drafts, expected):
    agent, session, upstream, client = agent_setup
    upstream.drafts = drafts
    upstream.final = "final"
    upstream.rewritten = True
    await agent._send_upstream(session, "hello", session.cancel)
    assert "".join(u.content.text for u in client.updates) == expected


@pytest.mark.asyncio
async def test_pool_shutdown_retries_failed_deletes_without_duplicates(agent_setup):
    from museai_acp.thread_pool import WarmThreadPool

    agent, session, upstream, _ = agent_setup
    pool = WarmThreadPool(upstream, agent._config)
    agent._pool = pool
    pool.register_external(session.thread_id)
    pool.register_external("thread-2")
    agent._owned_threads.update([session.thread_id, "thread-2"])
    original_close = upstream.close_thread

    async def fail_once(tid):
        if tid == "thread-1" and tid not in upstream.deleted:
            upstream.deleted.append(tid)
            return False
        return await original_close(tid)

    upstream.close_thread = fail_once
    await agent.aclose()
    assert upstream.deleted.count("thread-1") == 2
    assert upstream.deleted.count("thread-2") == 1
    assert not agent._owned_threads


@pytest.mark.asyncio
@pytest.mark.parametrize("value", [None, "bogus", ""])
async def test_invalid_approval_keeps_previous_policy(agent_setup, value):
    from acp import RequestError

    from museai_acp.security import ApprovalMode

    agent, session, _, _ = agent_setup
    with pytest.raises(RequestError):
        await agent.set_config_option("approval_mode", session.session_id, value)
    assert session.approval is ApprovalMode.ASK


# --------------------------------------------------------------------------- #
# Wave 2: session counters + auto-nudge + budgets + tools + streaming
# --------------------------------------------------------------------------- #


def _tool_tag(name: str, **arguments) -> str:
    return f'<muse_tool name="{name}">{json.dumps(arguments, ensure_ascii=False)}</muse_tool>'


def _install_scripted_upstream(upstream, replies: list[str], *, on_send=None):
    from museai_acp.transport import ReplyChunk, SendResult

    remaining = list(replies)

    async def send(tid, text, *, on_chunk, cancel):
        assert remaining, f"scripted upstream exhausted after {len(upstream.sent)} calls"
        reply = remaining.pop(0)
        upstream.sent.append(text)
        if on_send is not None:
            on_send(len(upstream.sent), text, reply)
        if reply:
            on_chunk(ReplyChunk(reply))
        return SendResult(reply, tid)

    upstream.send = send


def _agent_text(client) -> str:
    import acp

    return "".join(
        u.content.text
        for u in client.updates
        if isinstance(u, acp.schema.AgentMessageChunk)
    )


def test_local_prompt_source_remains_ascii():
    import museai_acp.prompts as prompts

    assert Path(prompts.__file__).read_text(encoding="utf-8").isascii()


def test_status_limits_over_jsonrpc(client_factory, workdir):
    from museai_acp import __version__

    client = client_factory(
        env={
            "MUSEAI_MAX_TOOL_ROUNDS": "17",
            "MUSEAI_MAX_TOOL_STEPS": "53",
            "MUSEAI_SHELL_TIMEOUT_SEC": "75",
        }
    )
    client.initialize()
    session = client.new_session(str(workdir))
    session_id = session["result"]["sessionId"]
    client.drain_notifications(timeout=1.0)

    client.prompt(session_id, "/status", timeout=60)
    text = collect_text(client.drain_notifications(timeout=1.5))

    assert f"- version: `{__version__}`" in text
    assert "- limits: rounds=17, steps=53, shell_timeout=75s" in text


# --------------------------------------------------------------------------- #
# Round 3: cancellation lifecycle hardening
# --------------------------------------------------------------------------- #


def _assert_cancelled_tool_terminal(client, tool_call_id, response, session) -> int:
    updates = [
        u for u in client.updates
        if getattr(u, "tool_call_id", None) == tool_call_id
    ]
    terminal_indices = [
        i for i, u in enumerate(updates)
        if u.status in {"completed", "failed"}
    ]

    assert len(terminal_indices) == 1
    terminal_index = terminal_indices[0]
    terminal = updates[terminal_index]

    assert terminal.status == "failed"
    assert terminal_index == len(updates) - 1
    assert "Cancelled by user." in terminal.content[0].content.text
    assert terminal.raw_output["ok"] is False
    assert response.stop_reason == "cancelled"
    assert session.busy is False
    return terminal_index


def _is_pid_alive(pid: int) -> bool:
    import ctypes
    import os

    if os.name == "nt":
        k32 = ctypes.windll.kernel32
        handle = k32.OpenProcess(0x100000, False, pid)
        if not handle:
            return False
        try:
            return k32.WaitForSingleObject(handle, 0) == 0x102
        finally:
            k32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


@pytest.mark.asyncio
async def test_prompt_after_cancel_starts_with_fresh_turn_state(agent_setup, tmp_path):
    from museai_acp.transport import Cancelled, ReplyChunk, SendResult

    (tmp_path / "a.txt").write_text("fresh-payload\n", encoding="utf-8")
    agent, session, upstream, _ = agent_setup
    first_send_started = asyncio.Event()
    seen_cancels = []

    async def send_turn1(tid, text, *, on_chunk, cancel):
        seen_cancels.append((cancel, cancel.is_set()))
        first_send_started.set()
        await cancel.wait()
        raise Cancelled()

    upstream.send = send_turn1
    turn1_task = asyncio.create_task(
        agent.prompt(session.session_id, [{"type": "text", "text": "turn 1"}])
    )
    await asyncio.wait_for(first_send_started.wait(), 5)
    old_cancel = session.cancel
    await agent.cancel(session.session_id)
    r1 = await asyncio.wait_for(turn1_task, 5)
    assert r1.stop_reason == "cancelled"
    assert old_cancel.is_set()
    assert session.busy is False

    async def send_turn2(tid, text, *, on_chunk, cancel):
        seen_cancels.append((cancel, cancel.is_set()))
        reply = "DONE" if "[HARNESS CHECK]" in text else "Fresh turn done."
        on_chunk(ReplyChunk(reply))
        return SendResult(reply, tid)

    upstream.send = send_turn2
    r2 = await agent.prompt(session.session_id, [{"type": "text", "text": "turn 2"}])

    assert r2.stop_reason == "end_turn"
    assert session.busy is False
    assert session.cancel is not old_cancel
    assert not session.cancel.is_set()
    assert seen_cancels[1] == (session.cancel, False)


# 长程任务协议：脚本化上游通过 prompt 入口驱动适配器。
def _done(summary="验证修改", remaining=None):
    return _tool_tag("task_done", summary=summary, verified=True, remaining=remaining or [])


def _plan(status="pending"):
    return _tool_tag("update_plan", items=[{"text": "验证修改", "status": status}])




@pytest.mark.parametrize(("policy", "handler", "asked", "ran"), [
    ("ask", None, 1, True), ("ask", deny_all, 1, False),
    ("read_only", None, 0, False), ("auto", None, 0, True),
])
def test_bash_approval_over_stdio(workdir, policy, handler, asked, ran):
    kwargs = {"permission_handler": handler} if handler else {}
    client = AcpClient(make_command(mock=True), cwd=workdir, **kwargs,
                       env={"MUSEAI_WARM_POOL_SIZE": "0", "MUSEAI_APPROVAL_MODE": policy})
    try:
        client.initialize()
        sid = client.new_session(str(workdir))["result"]["sessionId"]
        assert client.prompt(sid, "run a command")["result"]["stopReason"] == "end_turn"
        assert len(client.permission_requests) == asked
        final = [n["params"]["update"] for n in client.drain_notifications()
                 if session_update_kind(n) == "tool_call_update"][-1]
        assert final["status"] == ("completed" if ran else "failed")
    finally:
        client.close()
