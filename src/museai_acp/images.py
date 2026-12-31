"""Images the user attached: collect, shrink to muse.ai's limits, and upload.

Only two sources are opened: image blocks sent by the ACP client, and Rex's own
clipboard files (``rex-clipboard-<uuid>.png`` in the macOS temp folder), which the
terminal pastes as a path. Any other path in a message stays plain text.

Wire format: ``chat.stream`` takes image items next to the text item. A body that
does not fit one Noise frame is sent as a request without ``end_body`` followed by
``BodyChunk`` frames.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import re
import shutil
import stat
import subprocess
import tempfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

log = logging.getLogger("museai_acp.images")

MAX_IMAGES = 8
MAX_SOURCE_BYTES = 40 * 1024 * 1024
MAX_IMAGE_BYTES = 2 * 1024 * 1024
# The whole request may be 4 MiB; base64 adds a third and the text needs some room.
MAX_TOTAL_BYTES = 2800 * 1024
_CHUNK_BYTES = 16 * 1024
_ACCEPT_TIMEOUT_SEC = 20.0
# (longest side, JPEG quality), tried in order until the image fits.
_SHRINK_STEPS = ((2400, 85), (2000, 75), (1600, 65), (1200, 55), (800, 45))

_REX_PASTE_RE = re.compile(
    r"(?:/private)?/var/folders/[\w+-]+/[\w+-]+/T/"
    r"rex-clipboard-[0-9A-Fa-f]{8}(?:-[0-9A-Fa-f]{4}){3}-[0-9A-Fa-f]{12}"
    r"\.(?:png|jpe?g|gif|webp)(?![\w/.-]*\w)"
)

_STAGED_RE = re.compile(r"\[Image #\d+\]")
# What dsh-tui turns into an image block: a staged ``[Image #N]`` or an ``@`` image path.
_REFERENCE_RE = re.compile(
    r"\[Image #\d+\]|(?<!\S)@(?:\"[^\"\n]+|[^\s\"]+)\.(?:png|jpe?g|gif|webp)(?![\w.])",
    re.IGNORECASE,
)


class ImageError(ValueError):
    """An attached image cannot be sent; the message is shown to the user."""


@dataclass(frozen=True, slots=True)
class Image:
    data: bytes
    mime_type: str
    filename: str

    def item(self) -> dict[str, str]:
        return {
            "type": "image", "mime_type": self.mime_type, "filename": self.filename,
            "data_base64": base64.b64encode(self.data).decode("ascii"),
        }


def sniff(data: bytes) -> str | None:
    """Media type from the file signature; the declared type is not trusted."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def decode_block(data: str) -> bytes:
    if len(data) > MAX_SOURCE_BYTES * 4 // 3 + 4:
        raise ImageError("an attached image is larger than 40 MB")
    try:
        return base64.b64decode(data, validate=True)
    except ValueError as exc:
        raise ImageError("an attached image could not be decoded") from exc


def add_source(sources: list[bytes], data: bytes) -> int:
    """1-based number of the picture; the same picture is only added once."""
    if data not in sources:
        sources.append(data)
    return sources.index(data) + 1


def match_mentions(text: str, blocks: list[bytes]) -> dict[str, bytes]:
    """References the client already attached, mapped to the attached picture.

    dsh-tui turns ``@<path>`` into an image block but leaves the path in the text, and
    may resize the picture, so the bytes can differ from the file. Its blocks follow
    the order of the references. Unless the counts agree, nothing is assumed.
    """
    references = list(dict.fromkeys(
        (match.group(), 0 if match.group().startswith("[") else match.start())
        for match in _REFERENCE_RE.finditer(text)
    ))
    if len(references) != len(blocks):
        return {}
    return {name.lstrip('@"'): data for (name, _), data in zip(references, blocks, strict=True)}


def take_rex_pastes(text: str, sources: list[bytes],
                    attached: dict[str, bytes] | None = None) -> str:
    """Replace pasted Rex clipboard paths with ``[image N]`` and collect their bytes."""
    def replace(match: re.Match[str]) -> str:
        path = match.group()
        data = (attached or {}).get(path)
        return f"[image {add_source(sources, _read_paste(path) if data is None else data)}]"

    # In one pass per kind, so our own "[image N]" is never mistaken for dsh's "[Image #N]".
    text = _STAGED_RE.sub(
        lambda m: f"[image {add_source(sources, attached[m.group()])}]"
        if attached and m.group() in attached else m.group(), text)
    text = _REX_PASTE_RE.sub(replace, text)
    return re.sub(r'@("?)(\[image \d+\])\1', r"\2", text)


def _read_paste(path: str) -> bytes:
    try:
        # O_NOFOLLOW: a link with a clipboard name must not expose another file.
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
        with os.fdopen(fd, "rb") as source:
            info = os.fstat(source.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise ImageError("the pasted image is not a regular file")
            if info.st_size > MAX_SOURCE_BYTES:
                raise ImageError("the pasted image is larger than 40 MB")
            return source.read(MAX_SOURCE_BYTES + 1)
    except OSError as exc:
        raise ImageError(f"the pasted image could not be read ({exc.strerror})") from exc


def prepare(sources: list[bytes]) -> list[Image]:
    """Validate the images and shrink the ones that are too large. Blocking."""
    if len(sources) > MAX_IMAGES:
        raise ImageError(f"at most {MAX_IMAGES} images can be sent at once")
    total = sum(len(data) for data in sources)
    limit = MAX_IMAGE_BYTES
    if total > MAX_TOTAL_BYTES:
        limit = min(limit, MAX_TOTAL_BYTES // len(sources))
    images = []
    for number, data in enumerate(sources, 1):
        mime = sniff(data)
        if mime is None:
            raise ImageError(f"image {number} is not a PNG, JPEG, GIF or WebP file")
        if len(data) > limit:
            data, mime = _shrink(data, limit, number), "image/jpeg"
        images.append(Image(data, mime, f"image-{number}.{mime.split('/')[1]}"))
    return images


def _shrink(data: bytes, limit: int, number: int) -> bytes:
    sips = shutil.which("sips")
    if sips is None:
        raise ImageError(f"image {number} is too large (limit {limit // 1024} KB)")
    with tempfile.TemporaryDirectory(prefix="museai-acp-image-") as folder:
        source, target = Path(folder, "in"), Path(folder, "out.jpg")
        source.write_bytes(data)
        longest = _longest_side(sips, source)
        for side, quality in _SHRINK_STEPS:
            command = [sips, "-s", "format", "jpeg", "-s", "formatOptions", str(quality)]
            if longest > side:  # sips would also enlarge a smaller image
                command += ["--resampleHeightWidthMax", str(side)]
            command += [str(source), "--out", str(target)]
            try:
                subprocess.run(command, capture_output=True, timeout=30, check=True)
                result = target.read_bytes()
            except (OSError, subprocess.SubprocessError) as exc:
                raise ImageError(f"image {number} could not be resized") from exc
            if len(result) <= limit:
                log.info("image %d shrunk from %d to %d bytes", number, len(data), len(result))
                return result
    raise ImageError(f"image {number} is still too large after resizing")


def _longest_side(sips: str, source: Path) -> int:
    try:
        shown = subprocess.run([sips, "-g", "pixelWidth", "-g", "pixelHeight", str(source)],
                               capture_output=True, text=True, timeout=30, check=False).stdout
    except (OSError, subprocess.SubprocessError):
        return 0
    return max((int(n) for n in re.findall(r"pixel(?:Width|Height): (\d+)", shown)), default=0)


def open_chat_stream(gateway: Any, body: dict) -> None:
    """``chat.stream`` with a chunked body; raises when muse.ai refuses it.

    muse-cli's ``_open`` puts the whole body in one frame, which an image overflows.
    The caller holds the request lock, so this is the only reader and writer.
    """
    from muse_cli import gateway as mc

    route = mc.ROUTES["chat.stream"]
    service = mc.SERVICE_IDS.get(route.get("service", "daemon"), 0)
    raw = json.dumps(body).encode()
    sid = gateway.stream
    gateway.stream += 1

    request = mc.ApplicationRequest(verb=route["http"], path=route["path"], end_body=False)
    for key, value in (("x-request-id", str(uuid.uuid4())), ("content-type", "application/json")):
        header = request.headers.add()
        header.key, header.value = key, value
    frame = mc.ServiceFrame(stream_id=sid)
    frame.request.CopyFrom(request)
    gateway._send_envelope(service, frame.SerializeToString())
    for offset in range(0, len(raw), _CHUNK_BYTES):
        frame = mc.ServiceFrame(stream_id=sid)
        frame.body_chunk.data = raw[offset:offset + _CHUNK_BYTES]
        frame.body_chunk.end_body = offset + _CHUNK_BYTES >= len(raw)
        gateway._send_envelope(service, frame.SerializeToString())

    deadline = time.monotonic() + _ACCEPT_TIMEOUT_SEC
    while True:
        try:
            reply = gateway._read_frame(deadline=deadline)
        except TimeoutError:
            # It may still have been accepted, so never resend: polling decides.
            log.warning("no acknowledgement for the image upload; waiting for the reply")
            return
        if reply.stream_id != sid:
            continue
        kind = reply.WhichOneof("kind")
        if kind == "reset":
            raise mc.GatewayError(-1, f"image upload was reset: {reply.reset.reason}")
        if kind == "response":
            if not 200 <= reply.response.status < 300:
                detail = bytes(reply.response.body)[:300].decode("utf-8", "replace")
                raise mc.GatewayError(reply.response.status, detail)
            return
