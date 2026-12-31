"""Plain-text output, widget removal, and the cheaper probe / pool / prune paths."""

import time

import pytest

from museai_acp.acp_server import _promises_action
from museai_acp.prompts import PLAIN_TEXT_RULES, build_system_prompt
from museai_acp.session_store import SessionStore
from museai_acp.thread_pool import WarmThreadPool
from museai_acp.widgets import WIDGET_ONLY_NOTE, WidgetFilter
from test_acp_e2e import _agent_text, _install_scripted_upstream, agent_setup  # noqa: F401
from test_thread_pool import RecordingUpstream, _wait_until, config  # noqa: F401

MARKER = "[[hatch_widget:widget-0e47b30ea6c9]]"


@pytest.mark.parametrize("mode", ["local_coding", "cloud_muse"])
def test_both_modes_ask_for_plain_text(mode):
    assert PLAIN_TEXT_RULES in build_system_prompt(mode, "ask", "/tmp")


@pytest.mark.parametrize("size", [1, 2, 3, 7, 1000])
@pytest.mark.parametrize(("text", "expected"), [
    (f"Hi\n\n{MARKER}", "Hi\n\n"),
    (f"a{MARKER}b{MARKER}c", "abc"),
    ("x[0] [[wiki]] a[[1]] [", "x[0] [[wiki]] a[[1]] ["),
    ("cut [[hatch_widget:abc", "cut [[hatch_widget:abc"),
    ("[[[hatch_widget:a]]", "["),
])
def test_filter_is_independent_of_chunking(text, expected, size):
    widgets = WidgetFilter()
    out = "".join(widgets.feed(text[i:i + size]) for i in range(0, len(text), size))
    assert out + widgets.flush() == expected


@pytest.mark.parametrize("mode", ["local_coding", "cloud_muse"])
async def test_widget_never_reaches_client(agent_setup, mode):  # noqa: F811
    agent, session, upstream, client = agent_setup
    session.mode = mode
    _install_scripted_upstream(upstream, [f"What do you want to do first?\n\n{MARKER}"])
    await agent.prompt(session.session_id, [{"type": "text", "text": "hi"}])
    assert len(upstream.sent) == 1
    assert _agent_text(client).strip() == "What do you want to do first?"


async def test_widget_only_reply_is_explained(agent_setup):  # noqa: F811
    agent, session, upstream, client = agent_setup
    _install_scripted_upstream(upstream, [MARKER])
    await agent.prompt(session.session_id, [{"type": "text", "text": "hi"}])
    assert _agent_text(client) == WIDGET_ONLY_NOTE


async def test_plain_answer_costs_one_upstream_turn(agent_setup):  # noqa: F811
    agent, session, upstream, _client = agent_setup
    _install_scripted_upstream(upstream, ["Yes, Marketplace is connected."])
    await agent.prompt(session.session_id, [{"type": "text", "text": "hi"}])
    assert len(upstream.sent) == 1


@pytest.mark.parametrize(("reply", "expected"), [
    ("I\u2019ll take care of that.", True),
    ("Got it.", True),
    ("Okay, one moment.", True),
    ("The answer is:", True),
    ("2 + 2 is 4.", False),
    ("Once that is done, I can search Marketplace.", False),
])
def test_promise_detection(reply, expected):
    assert _promises_action(reply) is expected


def test_prune_only_runs_for_new_sessions(tmp_path, monkeypatch):
    store = SessionStore(tmp_path)
    prunes = []
    monkeypatch.setattr(store, "prune", lambda: prunes.append(1))
    now = time.time()
    record = {"session_id": "s", "cwd": "/", "created_at": now, "updated_at": now}
    for _ in range(3):
        store.save(record)
    assert len(prunes) == 1


async def test_idle_pool_stops_rewarming_until_next_session(config):  # noqa: F811
    config.warm_pool_idle_ttl_sec = 0.1
    upstream = RecordingUpstream(config)
    upstream._think_delay = 0
    pool = WarmThreadPool(upstream, config)
    try:
        await pool.start()
        assert await _wait_until(lambda: len(upstream.created) == 2, timeout=5)
        assert await _wait_until(lambda: len(upstream.deleted) == 2, timeout=5)
        assert not await _wait_until(lambda: len(upstream.created) > 2, timeout=1.5)
        assert await pool.acquire() is None
        assert await _wait_until(lambda: len(upstream.created) == 3, timeout=5)
    finally:
        await pool.aclose()
