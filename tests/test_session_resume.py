"""会话恢复与回放集成测试。"""
import asyncio
from types import SimpleNamespace

import pytest
from acp import RequestError

from museai_acp.acp_server import MuseAIAgent
from museai_acp.config import load_config
from museai_acp.transport import Cancelled, ReplyChunk, UpstreamError
from test_compaction import RecordingUpstream, ask, tool


async def make_agent(tmp_path):
    config = load_config()
    config.default_approval_mode = "auto"
    upstream = RecordingUpstream(config)
    agent = MuseAIAgent(config, upstream)
    updates = []

    async def session_update(**kwargs):
        updates.append(kwargs["update"])

    agent.on_connect(SimpleNamespace(session_update=session_update))
    return agent, upstream, updates


async def test_resume_new_instance_replay_and_handoff(tmp_path):
    (tmp_path / "AGENTS.md").write_text("PROJECT_RULE", encoding="utf-8")
    agent, upstream, _ = await make_agent(tmp_path)
    response = await agent.new_session(str(tmp_path))
    sid = response.session_id
    session = agent._sessions[sid]
    upstream.replies = [tool("bash", command="echo RESUME_CMD"), "Which option?"]
    await ask(agent, session, "FIRST_REQUEST")
    await ask(agent, session, "SECOND_REQUEST")
    await agent.close_session(sid)
    await agent.aclose()

    restored, fresh, updates = await make_agent(tmp_path)
    try:
        capabilities = (await restored.initialize(1)).agent_capabilities
        assert capabilities.load_session and capabilities.prompt_capabilities.embedded_context
        assert capabilities.session_capabilities.list is not None
        listing = await restored.list_sessions(str(tmp_path))
        assert listing.sessions[0].session_id == sid
        await restored.load_session(str(tmp_path), sid)
        chunks = [(u.session_update, u.content.text) for u in updates if hasattr(u, "content")]
        assert ("user_message_chunk", "FIRST_REQUEST") in chunks
        assert ("user_message_chunk", "SECOND_REQUEST") in chunks
        assert any(role == "agent_message_chunk" for role, _ in chunks)
        loaded = restored._sessions[sid]
        await restored.load_session(str(tmp_path), sid)
        assert fresh.created_count == 1
        await ask(restored, loaded, "CONTINUE")
        sent = fresh.messages[0][1]
        for expected in ("[CONTEXT HANDOFF]", "FIRST_REQUEST", "SECOND_REQUEST", "RESUME_CMD", "User request:"):
            assert expected in sent
        assert "PROJECT_RULE" not in sent and str(tmp_path) not in sent
        assert loaded.applied_mode == loaded.mode
        with pytest.raises(RequestError):
            await restored.load_session(str(tmp_path), "missing")
    finally:
        await restored.aclose()


async def test_disabled_persistence(tmp_path):
    config = load_config()
    config.persist_sessions = False
    agent = MuseAIAgent(config, RecordingUpstream(config))
    try:
        assert not (await agent.initialize(1)).agent_capabilities.load_session
        sid = (await agent.new_session(str(tmp_path))).session_id
        await agent.close_session(sid)
        assert not config.state_dir.exists()
        with pytest.raises(RequestError):
            await agent.load_session(str(tmp_path), sid)
    finally:
        await agent.aclose()


@pytest.mark.parametrize("failure", ["cancel", "error"])
async def test_save_partial_visible_turn_on_failure(tmp_path, failure):
    agent, upstream, _ = await make_agent(tmp_path)
    try:
        sid = (await agent.new_session(str(tmp_path))).session_id

        async def fail(thread_id, text, on_chunk=None, cancel=None):
            on_chunk(ReplyChunk("PARTIAL_VISIBLE"))
            await asyncio.sleep(0)
            if failure == "cancel":
                raise Cancelled()
            raise UpstreamError("test error")

        upstream.send = fail
        await agent.prompt(sid, [{"type": "text", "text": "REQUEST"}])
        record = agent._store.load(sid)
        assert record["transcript"][0] == {"role": "user", "text": "REQUEST"}
        assert "PARTIAL_VISIBLE" in record["transcript"][1]["text"]
    finally:
        await agent.aclose()


async def test_list_filter_and_pagination(tmp_path):
    agent, _upstream, _ = await make_agent(tmp_path)
    try:
        from test_session_store import record
        for i in range(52):
            agent._store.save(record(f"sess-{i}", cwd=str(tmp_path), title=str(i)))
        first = await agent.list_sessions(str(tmp_path))
        assert len(first.sessions) == 50 and first.next_cursor == "50"
        second = await agent.list_sessions(str(tmp_path), first.next_cursor)
        assert len(second.sessions) == 2 and second.next_cursor is None
        assert not (await agent.list_sessions(str(tmp_path / "elsewhere"))).sessions
        with pytest.raises(RequestError):
            await agent.list_sessions(cursor="bad")
    finally:
        await agent.aclose()


async def test_repeated_load_uses_requested_cwd_without_new_thread(tmp_path):
    agent, upstream, _ = await make_agent(tmp_path)
    try:
        sid = (await agent.new_session(str(tmp_path))).session_id
        other = tmp_path / "other"
        other.mkdir()
        await agent.load_session(str(other), sid)
        assert agent._sessions[sid].cwd == str(other.resolve())
        assert upstream.created_count == 1
    finally:
        await agent.aclose()
