"""Images reach muse.ai; ordinary paths are neither commands nor opened."""

import base64
import json
import os
import shutil
import struct
import uuid
import zlib
from pathlib import Path

import pytest

from museai_acp import images
from museai_acp.config import load_config
from museai_acp.images import MAX_IMAGE_BYTES, Image, ImageError, prepare, take_rex_pastes
from museai_acp.transport import MuseCliTransport, ReplyChunk, SendResult, UpstreamError
from test_acp_e2e import _agent_text, agent_setup  # noqa: F401


def png(width=2, height=2, noise=False):
    rows = b"".join(b"\0" + (os.urandom(width * 3) if noise else b"\xff\0\0" * width)
                    for _ in range(height))

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows, 1)) + chunk(b"IEND", b""))


def paste_name():
    return f"rex-clipboard-{str(uuid.uuid4()).upper()}.png"


@pytest.fixture
def paste(tmp_path, monkeypatch):
    """A Rex paste; the pattern is pointed at the test folder instead of /var/folders."""
    import re

    real = r"(?:/private)?/var/folders/[\w+-]+/[\w+-]+/T/"
    pattern = images._REX_PASTE_RE.pattern
    assert pattern.startswith(real)
    monkeypatch.setattr(images, "_REX_PASTE_RE",
                        re.compile(re.escape(str(tmp_path) + "/") + pattern[len(real):]))
    path = tmp_path / paste_name()
    path.write_bytes(png())
    return path


def record(upstream, replies=("ok",)):
    calls, queue = [], iter(replies)

    async def send(tid, text, *, on_chunk, cancel, images=()):
        calls.append((text, images))
        reply = next(queue)
        on_chunk(ReplyChunk(reply))
        return SendResult(reply, tid)

    upstream.send = send
    return calls


async def ask(agent, session, *blocks):
    return await agent.prompt(session.session_id, list(blocks))


@pytest.mark.parametrize("mode", ["local_coding", "cloud_muse"])
async def test_pasted_rex_path_sends_the_picture(agent_setup, paste, mode):  # noqa: F811
    agent, session, upstream, client = agent_setup
    session.mode = mode
    calls = record(upstream)
    await ask(agent, session, {"type": "text", "text": f"{paste} Are u not able to see"})
    text, sent = calls[0]
    assert text.endswith("[image 1] Are u not able to see")
    assert "rex-clipboard" not in text
    assert [(i.data, i.mime_type) for i in sent] == [(png(), "image/png")]
    assert "Unknown command" not in _agent_text(client)


async def test_image_block_is_sent_once_per_turn(agent_setup):  # noqa: F811
    from museai_acp.security import ApprovalMode

    agent, session, upstream, _client = agent_setup
    session.approval = ApprovalMode.AUTO
    calls = record(upstream, ['<muse_tool name="bash">{"command": "true"}</muse_tool>', "ok"])
    block = {"type": "image", "data": base64.b64encode(png()).decode(), "mimeType": "image/png"}
    await ask(agent, session, {"type": "text", "text": "look"}, block)
    assert [len(sent) for _, sent in calls] == [1, 0]
    assert session.transcript[0]["text"] == "look\n\n[image 1]"


@pytest.mark.parametrize("text", [
    "/var/log/system.log what is this", "/Users/me/photo.png", "/tmp/a", "//", "/ hi",
])
async def test_paths_are_messages_not_commands(agent_setup, text):  # noqa: F811
    agent, session, upstream, client = agent_setup
    calls = record(upstream)
    await ask(agent, session, {"type": "text", "text": text})
    assert calls[0][0].endswith(text.strip()) and calls[0][1] == ()
    assert "Unknown command" not in _agent_text(client)


async def test_commands_still_work(agent_setup):  # noqa: F811
    agent, session, upstream, client = agent_setup
    calls = record(upstream)
    for text in ("/help", "/mode cloud_muse", "/nope"):
        await ask(agent, session, {"type": "text", "text": text})
    assert calls == [] and session.mode == "cloud_muse"
    assert "Unknown command `/nope`" in _agent_text(client)


def image_block(data):
    return {"type": "image", "data": base64.b64encode(data).decode(), "mimeType": "image/png"}


@pytest.mark.parametrize("resized", [False, True])
@pytest.mark.parametrize("quote", ["", '"'])
async def test_dsh_mention_with_its_block_is_one_picture(agent_setup, paste, resized, quote):  # noqa: F811
    agent, session, upstream, _client = agent_setup
    calls = record(upstream)
    block = png(1, 1) if resized else png()
    await ask(agent, session, {"type": "text", "text": f"@{quote}{paste}{quote} Can u see the image"},
              image_block(block))
    text, sent = calls[0]
    assert text.endswith("User request:\n[image 1] Can u see the image")
    assert [i.data for i in sent] == [block]


async def test_mentions_and_staged_images_keep_their_order(agent_setup, paste):  # noqa: F811
    agent, session, upstream, _client = agent_setup
    calls = record(upstream)
    first, second, third = png(1, 1), png(3, 3), png(4, 4)
    await ask(agent, session, {"type": "text", "text": f"[Image #1] vs @{paste} vs @a.png"},
              image_block(first), image_block(second), image_block(third))
    text, sent = calls[0]
    assert text.endswith("[image 1] vs [image 2] vs @a.png\n\n[image 3]")
    assert [i.data for i in sent] == [first, second, third]


async def test_mention_dsh_could_not_attach_is_still_sent(agent_setup, paste):  # noqa: F811
    agent, session, upstream, _client = agent_setup
    calls = record(upstream)
    await ask(agent, session, {"type": "text", "text": f"@{paste} vs @other.png"},
              image_block(png(3, 3)))
    assert [i.data for i in calls[0][1]] == [png(), png(3, 3)]


def test_only_real_rex_paste_paths_match():
    name = paste_name()
    for path in (f"/Users/me/{name}", f"/tmp/{name}", f"/var/folders/a/b/T/x/{name}",
                 "/var/folders/a/b/T/other.png", "/var/folders/a/b/T/rex-clipboard-x.png",
                 f"/var/folders/a/b/T/{name}/../../secret.png", f"/var/folders/a/b/T/{name}.txt"):
        found = []
        assert take_rex_pastes(path, found) == path and found == []


async def test_bad_pastes_are_reported_and_not_sent(agent_setup, paste):  # noqa: F811
    agent, session, upstream, client = agent_setup
    calls = record(upstream)
    secret = paste.with_name("secret.png")
    paste.rename(secret)
    await ask(agent, session, {"type": "text", "text": str(paste)})
    paste.symlink_to(secret)
    await ask(agent, session, {"type": "text", "text": str(paste)})
    paste.unlink()
    paste.write_text("not an image")
    await ask(agent, session, {"type": "text", "text": str(paste)})
    assert calls == []
    assert _agent_text(client).count("Your message was not sent") == 3


@pytest.mark.skipif(shutil.which("sips") is None, reason="needs macOS sips")
def test_large_images_are_shrunk():
    big = png(1100, 1100, noise=True)
    assert len(big) > MAX_IMAGE_BYTES
    [image] = prepare([big])
    assert image.mime_type == "image/jpeg" and len(image.data) <= MAX_IMAGE_BYTES
    many = prepare([big] * 3)
    assert sum(len(i.data) for i in many) <= images.MAX_TOTAL_BYTES


def test_limits_and_no_resizer(monkeypatch):
    monkeypatch.setattr(images.shutil, "which", lambda _name: None)
    with pytest.raises(ImageError, match="too large"):
        prepare([png() + b"x" * MAX_IMAGE_BYTES])
    with pytest.raises(ImageError, match="at most"):
        prepare([png()] * 9)
    with pytest.raises(ImageError, match="decoded"):
        images.decode_block("%%%")


class FakeGateway:
    def __init__(self, status=200):
        self.stream, self.status, self.frames = 7, status, []

    def _send_envelope(self, service, data):
        from muse_cli import gateway as mc

        frame = mc.ServiceFrame()
        frame.ParseFromString(data)
        self.frames.append(frame)

    def _read_frame(self, deadline=None):
        from muse_cli import gateway as mc

        reply = mc.ServiceFrame(stream_id=7)
        reply.response.status = self.status
        reply.response.body = b"nope"
        return reply


def test_upload_is_chunked_and_reassembles():
    gateway = FakeGateway()
    transport = MuseCliTransport(load_config())
    data = os.urandom(100_000)
    transport._dispatch_blocking(gateway, "t1", "what is this", (Image(data, "image/png", "a.png"),))
    first, *chunks = gateway.frames
    assert first.request.path == "/chat/stream" and not first.request.end_body
    assert all(len(f.SerializeToString()) < 65535 for f in gateway.frames)
    assert [f.body_chunk.end_body for f in chunks] == [False] * (len(chunks) - 1) + [True]
    body = json.loads(b"".join(f.body_chunk.data for f in chunks))
    assert body["session_id"] == "t1"
    assert body["items"][0] == {"type": "text", "text": "what is this"}
    assert base64.b64decode(body["items"][1].pop("data_base64")) == data
    assert body["items"][1] == {"type": "image", "mime_type": "image/png", "filename": "a.png"}
    assert gateway.stream == 8


def test_rejected_upload_is_an_error():
    transport = MuseCliTransport(load_config())
    with pytest.raises(UpstreamError, match="413"):
        transport._dispatch_blocking(
            FakeGateway(413), "t", "x", (Image(png(), "image/png", "a.png"),))


def test_client_is_told_images_work(tmp_path):
    from acp_harness import AcpClient, collect_text, make_command

    client = AcpClient(make_command(mock=True), cwd=tmp_path, env={"MUSEAI_WARM_POOL_SIZE": "0"})
    try:
        caps = client.initialize()["result"]["agentCapabilities"]
        assert caps["promptCapabilities"]["image"] is True
        sid = client.new_session(str(tmp_path))["result"]["sessionId"]
        client.request("session/prompt", {"sessionId": sid, "prompt": [
            {"type": "image", "mimeType": "image/png", "data": base64.b64encode(png()).decode()}]})
        assert "Received 1 image(s)" in collect_text(client.drain_notifications())
    finally:
        client.close()


def test_paste_folder_is_the_macos_temp_folder():
    if Path("/var/folders").exists():
        assert images._REX_PASTE_RE.search(f"/var/folders/6b/abc_123/T/{paste_name()}")
