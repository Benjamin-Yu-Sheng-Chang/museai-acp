"""The session log: Claude Code's JSONL layout, append-only, crash-safe."""
import json
import os
import stat
from pathlib import Path

import pytest

from museai_acp.session_store import SessionStore, is_command

STATE = {"mode": "local_coding", "approval": "ask", "summary": ""}
CHAT = [
    {"role": "user", "text": "what day is it"},
    {"role": "assistant", "text": "Checking."},
    {"role": "call", "id": "toolu_1", "name": "bash", "input": {"command": "date"}},
    {"role": "result", "id": "toolu_1", "text": "Thursday", "ok": True},
    {"role": "assistant", "text": "Thursday \u4e2d"},
]


def lines(store, sid="s1"):
    return [json.loads(line) for line in store._find(sid).read_text(encoding="utf-8").splitlines()]


def test_claude_layout_and_round_trip(tmp_path):
    store = SessionStore(tmp_path)
    assert store.append("s1", "/Users/me/my.app", CHAT[:2], STATE)
    assert store.append("s1", "/Users/me/my.app", CHAT[2:], STATE)
    path = tmp_path / "projects/-Users-me-my-app/s1.jsonl"
    assert store._find("s1") == path
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE(tmp_path.joinpath("projects").stat().st_mode) == 0o700
    messages = [r for r in lines(store) if r["type"] != "museai-state"]
    assert [r["type"] for r in messages] == ["user", "assistant", "assistant", "user", "assistant"]
    assert [r["parentUuid"] for r in messages] == [None] + [r["uuid"] for r in messages[:-1]]
    assert messages[2]["message"]["content"][0]["name"] == "Bash"
    assert len(lines(store)) == len(messages) + 1  # the state is written once

    fresh = SessionStore(tmp_path)
    assert fresh.load("s1") == {**STATE, "entries": CHAT}
    fresh.append("s1", "/elsewhere", [{"role": "user", "text": "more"}], {**STATE, "mode": "cloud_muse"})
    added = lines(store)[-2:]
    assert added[0]["parentUuid"] == messages[-1]["uuid"]
    assert SessionStore(tmp_path).load("s1")["mode"] == "cloud_muse"
    assert fresh._find("s1") == path


def test_nothing_is_cut_or_expired(tmp_path):
    store = SessionStore(tmp_path)
    big = [{"role": "user", "text": "\u4e2d" * 9000}] * 65
    store.append("s1", "/repo", big, STATE)
    os.utime(store._find("s1"), (0, 0))
    fresh = SessionStore(tmp_path)
    assert len(fresh.list()) == 1 and fresh.load("s1")["entries"] == big


def test_line_cut_off_by_a_crash(tmp_path):
    store = SessionStore(tmp_path)
    store.append("s1", "/repo", CHAT[:2], STATE)
    with store._find("s1").open("a") as output:
        output.write('{"type": "user", "mess')
    fresh = SessionStore(tmp_path)
    assert fresh.load("s1")["entries"] == CHAT[:2]
    fresh.append("s1", "/repo", CHAT[4:], STATE)
    assert SessionStore(tmp_path).load("s1")["entries"] == [*CHAT[:2], CHAT[4]]


def test_list_filters_and_skips_empty(tmp_path):
    store = SessionStore(tmp_path)
    store.append("s1", "/repo", [{"role": "user", "text": "/status"}], STATE)
    assert store.list() == []
    store.append("s1", "/repo", [{"role": "user", "text": "/tmp/a\nis  what"}], STATE)
    store.append("s2", "/other", CHAT, STATE)
    assert [r["title"] for r in store.list("/repo")] == ["/tmp/a is what"]
    assert {r["session_id"] for r in store.list()} == {"s1", "s2"}
    assert store.load("../s1") is None and store.load("*") is None


def test_disabled_and_failure(tmp_path):
    store = SessionStore(tmp_path / "off", enabled=False)
    assert store.append("s1", "/repo", CHAT, STATE)
    assert store.list() == [] and store.load("s1") is None
    assert not (tmp_path / "off").exists()
    blocked = tmp_path / "file"
    blocked.write_text("x")
    assert SessionStore(blocked).append("s1", "/repo", CHAT, STATE) is False


def test_lone_surrogate_is_saved(tmp_path):
    store = SessionStore(tmp_path)
    assert store.append("s1", "/repo", [{"role": "user", "text": "a\ud800b"}], STATE)
    assert store.load("s1")["entries"][0]["text"] == "a?b"


def test_is_command():
    assert is_command("/clear") and is_command(" /mode x") and not is_command("/var/x hi")


def test_config_default_state_dir_respects_isolated_env(tmp_path, monkeypatch):
    import conftest
    from museai_acp.config import Config
    from museai_acp.session_store import default_state_dir

    defaults = Config(tmp_path / "cookies", tmp_path / "tokens", tmp_path / "config")
    assert defaults.state_dir == tmp_path / "state"
    assert not conftest._is_under_real_state_dir(defaults.state_dir)

    with pytest.raises(AssertionError, match="real user session directory"):
        SessionStore(conftest._REAL_STATE_DIR)

    monkeypatch.delenv("MUSEAI_STATE_DIR", raising=False)
    assert default_state_dir() == Path.home() / ".museai_acp"


def test_acp_subprocess_inherits_isolated_state_dir(tmp_path):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from acp_harness import AcpClient, make_command

    client = AcpClient(
        make_command(mock=True),
        cwd=tmp_path,
        env={"MUSEAI_WARM_POOL_SIZE": "0"},
    )
    try:
        client.initialize()
        response = client.new_session(str(tmp_path))
        sid = response["result"]["sessionId"]
        assert not (tmp_path / "state").exists()  # an unused session leaves no file
        client.prompt(sid, "hello")
        client.request("session/close", {"sessionId": sid})
    finally:
        assert client.close() == 0

    assert list((tmp_path / "state/projects").glob(f"*/{sid}.jsonl"))
