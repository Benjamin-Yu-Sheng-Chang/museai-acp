"""bash is the only local tool, and nothing local leaks without approval."""

import asyncio
import time
from types import SimpleNamespace

import pytest

from museai_acp.acp_server import _flatten_prompt
from museai_acp.prompts import build_system_prompt
from museai_acp.security import ApprovalMode
from museai_acp.tools import run_bash
from museai_acp.transport import ReplyChunk, SendResult
from test_acp_e2e import _agent_text, agent_setup  # noqa: F401


def bash(command, **extra):
    import json

    return f'<muse_tool name="bash">{json.dumps({"command": command, **extra})}</muse_tool>'


def script(upstream, replies):
    queue = iter(replies)

    async def send(tid, text, *, on_chunk, cancel):
        upstream.sent.append(text)
        reply = next(queue)
        on_chunk(ReplyChunk(reply))
        return SendResult(reply, tid)

    upstream.send = send


def answer(client, option):
    async def request_permission(**kwargs):
        client.permission_requests.append(kwargs)
        return SimpleNamespace(outcome=SimpleNamespace(outcome="selected", option_id=option))

    client.request_permission = request_permission


async def ask(agent, session, text="go"):
    return await agent.prompt(session.session_id, [{"type": "text", "text": text}])


def statuses(client):
    return [u.status for u in client.updates if hasattr(u, "tool_call_id")]


async def test_every_command_asks_even_reads_and_repeats(agent_setup, tmp_path):  # noqa: F811
    agent, session, upstream, client = agent_setup
    (tmp_path / "private.txt").write_text("x")
    answer(client, "allow_once")
    script(upstream, [bash("ls"), bash("ls"), "ok"])
    await ask(agent, session)
    assert len(client.permission_requests) == 2
    request = client.permission_requests[0]
    assert {o.kind for o in request["options"]} == {"allow_once", "reject_once"}
    assert "sent to muse.ai" in request["tool_call"].content[0].content.text
    assert "private.txt" in upstream.sent[1]


@pytest.mark.parametrize("option", ["reject_once", "allow_always", "", "other"])
async def test_only_an_explicit_allow_runs(agent_setup, tmp_path, option):  # noqa: F811
    agent, session, upstream, client = agent_setup
    answer(client, option)
    script(upstream, [bash("touch made; ls"), "ok"])
    await ask(agent, session)
    assert not (tmp_path / "made").exists()
    assert "denied" in upstream.sent[1]
    assert statuses(client)[-1] == "failed"


async def test_read_only_refuses_and_auto_runs(agent_setup, tmp_path):  # noqa: F811
    agent, session, upstream, client = agent_setup
    session.approval = ApprovalMode.READ_ONLY
    script(upstream, [bash("touch a"), "ok", bash("touch b"), "ok"])
    await ask(agent, session)
    session.approval = ApprovalMode.AUTO
    await ask(agent, session)
    assert not (tmp_path / "a").exists() and (tmp_path / "b").exists()
    assert client.permission_requests == []
    assert "Current approval policy: AUTO" in upstream.sent[2]


async def test_auto_still_asks_for_global_installs(agent_setup):  # noqa: F811
    agent, session, upstream, client = agent_setup
    session.approval = ApprovalMode.AUTO
    answer(client, "reject_once")
    script(upstream, [bash("npm install -g thing"), "ok"])
    await ask(agent, session)
    assert len(client.permission_requests) == 1


@pytest.mark.parametrize("name", ["list_files", "read_file", "run_shell", "web_fetch", "mcp__x__y"])
async def test_other_tools_do_not_exist(agent_setup, name):  # noqa: F811
    agent, session, upstream, client = agent_setup
    session.approval = ApprovalMode.AUTO
    script(upstream, [f'<muse_tool name="{name}">{{"path": "."}}</muse_tool>', "ok"])
    await ask(agent, session)
    assert "The only tool is bash" in upstream.sent[1]
    assert statuses(client) == []


async def test_nothing_about_the_folder_is_sent(agent_setup, tmp_path):  # noqa: F811
    agent, session, upstream, client = agent_setup
    for name in ("AGENTS.md", "CLAUDE.md", "MUSE.md"):
        (tmp_path / name).write_text("SECRET-RULES")
    script(upstream, ["hello"])
    await ask(agent, session, "Can u see the market place")
    assert len(upstream.sent) == 1
    assert str(tmp_path) not in upstream.sent[0]
    assert "SECRET-RULES" not in upstream.sent[0]
    assert client.permission_requests == []


def test_links_are_named_but_never_opened(tmp_path):
    secret = tmp_path / "notes.txt"
    secret.write_text("SECRET")
    text, images = _flatten_prompt([
        {"type": "text", "text": "see"},
        {"type": "resource_link", "uri": secret.as_uri(), "name": str(secret)},
        {"type": "resource", "resource": {"uri": secret.as_uri(), "text": "pasted"}},
    ])
    assert images == []
    assert "SECRET" not in text and str(tmp_path) not in text
    assert "notes.txt" in text and "pasted" in text


def test_prompts_offer_only_bash():
    local = build_system_prompt("local_coding", "ask")
    assert '<muse_tool name="bash">' in local
    assert "list_files" not in local and "read_file" not in local
    assert '<muse_tool name="' not in build_system_prompt("cloud_muse", "ask")
    assert len(local) < 3500


async def test_budgets_stop_the_loop(agent_setup):  # noqa: F811
    agent, session, upstream, client = agent_setup
    session.approval = ApprovalMode.AUTO
    agent._config.max_tool_rounds = 2
    script(upstream, [bash("true")] * 3)
    await ask(agent, session)
    assert len(upstream.sent) == 3
    assert "command budget" in _agent_text(client)

    agent._config.max_calls_per_round = 1
    script(upstream, [bash("echo one") + bash("echo two"), "ok"])
    await ask(agent, session)
    assert "one" in upstream.sent[-1] and "1 more call(s) were not run" in upstream.sent[-1]


async def test_cancel_kills_the_running_command(agent_setup, tmp_path):  # noqa: F811
    agent, session, upstream, client = agent_setup
    session.approval = ApprovalMode.AUTO
    script(upstream, [bash("touch started; sleep 5; touch finished")])
    started = time.monotonic()
    turn = asyncio.create_task(ask(agent, session))
    while not (tmp_path / "started").exists():
        await asyncio.sleep(0.02)
    await agent.cancel(session.session_id)
    assert (await turn).stop_reason == "cancelled"
    assert time.monotonic() - started < 4
    assert not (tmp_path / "finished").exists()
    assert statuses(client).count("failed") == 1 and statuses(client)[-1] == "failed"
    assert len(upstream.sent) == 1


async def test_output_streams_before_the_result(agent_setup):  # noqa: F811
    agent, session, upstream, client = agent_setup
    session.approval = ApprovalMode.AUTO
    script(upstream, [bash("echo early; sleep 0.8; echo late"), "ok"])
    await ask(agent, session)
    updates = [u for u in client.updates if hasattr(u, "tool_call_id")]
    live = [u for u in updates if u.status == "in_progress" and u.content]
    assert live and "early" in live[0].content[0].content.text
    assert "late" not in live[0].content[0].content.text
    assert updates[-1].status == "completed" and "late" in updates[-1].content[0].content.text


def test_run_bash_results(tmp_path):
    assert run_bash(str(tmp_path), "[[ a == a ]] && echo $BASH_VERSION").ok
    failed = run_bash(str(tmp_path), "echo bad >&2; exit 3")
    assert not failed.ok and "exit code 3" in failed.output and "bad" in failed.output
    slow = run_bash(str(tmp_path), "sleep 5", 1)
    assert not slow.ok and "timed out after 1s" in slow.output
    assert not run_bash(str(tmp_path), "  ").ok


async def test_bad_arguments_are_reported(agent_setup):  # noqa: F811
    agent, session, upstream, _client = agent_setup
    session.approval = ApprovalMode.AUTO
    script(upstream, [bash(""), bash("true", timeout_sec="soon"), "ok"])
    await ask(agent, session)
    assert "[ERROR] Expected" in upstream.sent[1]
    assert "[ERROR] invalid arguments" in upstream.sent[2]


async def test_mcp_servers_are_ignored(agent_setup, tmp_path):  # noqa: F811
    agent, *_ = agent_setup
    server = SimpleNamespace(name="x", command="touch", args=[str(tmp_path / "ran")], env=[])
    await agent.new_session(str(tmp_path), mcp_servers=[server])
    assert not (tmp_path / "ran").exists()
