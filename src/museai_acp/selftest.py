"""Offline self-checks backing ``museai-acp --selftest``.

Everything here must run without a muse.ai account and without network access,
so CI and a fresh user can both get a meaningful answer. The login probe is the
one check that may report "skipped" rather than pass/fail.

The report is a flat list of checks with an overall ``ok`` flag; the CLI prints
it as JSON so it can be asserted on in tests and read by a human alike.
"""

from __future__ import annotations

import dataclasses
import json
import platform
import sys
from dataclasses import dataclass, field

from . import __version__
from .config import Config
from .parser import TextEvent, ToolCall, ToolCallParser, ToolParseError
from .security import ApprovalMode, global_env_mutation_reason
from .tools import truncate_middle


@dataclass(slots=True)
class Check:
    name: str
    status: str  # "pass" | "fail" | "skip"
    detail: str = ""


@dataclass(slots=True)
class Report:
    version: str
    python: str
    platform: str
    checks: list[Check] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return all(check.status in {"pass", "skip"} for check in self.checks)

    def add(self, name: str, passed: bool | None, detail: str = "") -> None:
        status = "skip" if passed is None else ("pass" if passed else "fail")
        self.checks.append(Check(name=name, status=status, detail=detail))

    def to_dict(self) -> dict:
        return {
            "tool": "museai-acp",
            "version": self.version,
            "python": self.python,
            "platform": self.platform,
            "ok": self.ok,
            "summary": {
                "pass": sum(1 for c in self.checks if c.status == "pass"),
                "fail": sum(1 for c in self.checks if c.status == "fail"),
                "skip": sum(1 for c in self.checks if c.status == "skip"),
            },
            "checks": [dataclasses.asdict(check) for check in self.checks],
        }


def run_selftest(config: Config) -> Report:
    report = Report(
        version=__version__,
        python=sys.version.split()[0],
        platform=f"{platform.system()} {platform.release()} ({sys.platform})",
    )

    _check_dependencies(report)
    _check_jsonrpc_framing(report)
    _check_parser(report)
    _check_approval(report)
    _check_truncation(report)
    _check_mock_loop(report, config)
    _check_muse_cli(report, config)

    return report


# --------------------------------------------------------------------------- #
# individual checks
# --------------------------------------------------------------------------- #


def _check_dependencies(report: Report) -> None:
    try:
        import acp

        version = getattr(acp, "PROTOCOL_VERSION", None)
        report.add(
            "acp_sdk",
            version == 1,
            f"agent-client-protocol present, PROTOCOL_VERSION={version}",
        )
    except ImportError as exc:
        report.add("acp_sdk", False, f"agent-client-protocol is not importable: {exc}")


def _check_jsonrpc_framing(report: Report) -> None:
    """A JSON-RPC frame must serialize to exactly one line with no raw newlines."""
    payload = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "session/update",
        "params": {
            "sessionId": "s1",
            "update": {
                "sessionUpdate": "agent_message_chunk",
                "content": {"type": "text", "text": "line one\nline two\r\nline three"},
            },
        },
    }
    encoded = json.dumps(payload)
    single_line = "\n" not in encoded and "\r" not in encoded
    decodes = json.loads(encoded) == payload
    report.add(
        "jsonrpc_framing",
        single_line and decodes,
        f"framed into {len(encoded)} bytes, embedded newlines escaped, round-trip ok"
        if single_line and decodes
        else "frame contained a raw newline or failed to round-trip",
    )


def _check_parser(report: Report) -> None:
    """Text/tool/tag-split behaviour, including a mid-tag chunk boundary."""
    cases: list[tuple[str, bool, str]] = []

    # 1. plain text streams through untouched
    parser = ToolCallParser()
    events = parser.feed("hello world") + parser.flush()
    cases.append(
        ("plain text", "".join(e.text for e in events if isinstance(e, TextEvent))
         == "hello world", "text passes through")
    )

    # 2. a tag split across chunks still parses, and its body never leaks
    parser = ToolCallParser()
    collected: list = []
    for piece in ['Sure.\n<muse_to', 'ol name="bash">{"pa', 'th": "a.py"}</muse_tool>']:
        collected.extend(parser.feed(piece))
    collected.extend(parser.flush())
    calls = [e for e in collected if isinstance(e, ToolCall)]
    text = "".join(e.text for e in collected if isinstance(e, TextEvent))
    cases.append(
        ("split tag", len(calls) == 1 and calls[0].name == "bash"
         and calls[0].arguments == {"path": "a.py"}, "call parsed across chunk boundaries")
    )
    cases.append(
        ("no tag leakage", "<muse_tool" not in text and "bash" not in text,
         "tag markup stayed out of the visible text")
    )

    # 3. a truncated tag is reported, not silently swallowed
    parser = ToolCallParser()
    events = parser.feed('<muse_tool name="bash">{"path": "x"}') + parser.flush()
    cases.append(
        ("truncated tag", any(isinstance(e, ToolParseError) for e in events),
         "unterminated tag reported as an error")
    )

    # 4. malformed JSON is repaired when it is recoverable
    parser = ToolCallParser()
    events = parser.feed(
        '<muse_tool name="bash">```json\n{"path": ".",}\n```</muse_tool>'
    ) + parser.flush()
    calls = [e for e in events if isinstance(e, ToolCall)]
    cases.append(
        ("json repair", len(calls) == 1 and calls[0].arguments == {"path": "."},
         "fenced JSON with a trailing comma was repaired")
    )

    # 5. a lone "<" that never becomes a tag is still emitted
    parser = ToolCallParser()
    events = parser.feed("2 < 3") + parser.flush()
    cases.append(
        ("lone lt", "".join(e.text for e in events if isinstance(e, TextEvent)) == "2 < 3",
         "a '<' that is not a tag is still text")
    )

    failures = [name for name, passed, _ in cases if not passed]
    report.add(
        "stream_parser",
        not failures,
        f"{len(cases)} parser cases passed" if not failures
        else f"failing cases: {', '.join(failures)}",
    )


def _check_approval(report: Report) -> None:
    """Global installs must always prompt; the default mode must be ask."""
    flagged = global_env_mutation_reason("npm install -g x") is not None
    clean = global_env_mutation_reason("ls") is None
    default_ask = ApprovalMode.parse(None) is ApprovalMode.ASK
    report.add("approval_policy", flagged and clean and default_ask,
               "ask is the default; global installs always prompt")


def _check_truncation(report: Report) -> None:
    text = "A" * 5000 + "B" * 5000
    clipped = truncate_middle(text, 1000)
    ok = len(clipped) <= 1200 and clipped.startswith("A") and clipped.endswith("B")
    report.add("output_truncation", ok, f"10000 chars clipped to {len(clipped)}")


def _check_mock_loop(report: Report, config: Config) -> None:
    """Drive the mock backend through one tool-loop turn, offline."""
    import asyncio

    from .mock_gateway import MockUpstream

    async def scenario() -> tuple[bool, str]:
        mock = MockUpstream(config)
        await mock.start()
        try:
            thread = await mock.create_thread("selftest")
            first = (await mock.send(thread, "run a command")).text
            if '<muse_tool name="bash">' not in first:
                return False, "first mock reply had no bash call"
            second = (await mock.send(
                thread, "Results of your bash commands:\n\n[OK] hello museai-acp")).text
            if "Done" not in second:
                return False, "mock did not conclude the turn"

            deleted = await mock.close_thread(thread)
            if not deleted:
                return False, "mock could not delete its thread"
            return True, "bash loop completed and thread cleaned up"
        finally:
            await mock.aclose()

    try:
        passed, detail = asyncio.run(scenario())
    except Exception as exc:  # noqa: BLE001
        passed, detail = False, f"mock loop raised {type(exc).__name__}: {exc}"
    report.add("mock_tool_loop", passed, detail)


def _check_muse_cli(report: Report, config: Config) -> None:
    """Probe muse-cli and login state. Never fails the run when absent."""
    try:
        from muse_cli import gateway as gateway_module
    except ImportError:
        report.add("muse_cli", False, "the muse-cli package is not importable")
        return

    symbols = ["Gateway", "AuthError", "GatewayError", "load_cookies"]
    missing = [name for name in symbols if not hasattr(gateway_module, name)]
    report.add(
        "muse_cli",
        not missing,
        f"gateway symbols present: {', '.join(symbols)}" if not missing
        else f"muse-cli is missing expected symbols: {', '.join(missing)}",
    )

    state = config.credential_state()
    if state == "present":
        # Credentials exist, so actually prove them: the same two HTTP calls
        # `login` and `whoami` make. A self-test that only stats a file would
        # report "pass" for an expired cookie, which is worse than no check.
        from . import auth

        jar = auth.read_existing(config.cookies_file)
        if jar is None:
            report.add(
                "muse_login",
                False,
                f"credentials at {config.cookies_file} could not be parsed. "
                "Run `museai-acp login --force`.",
            )
            return
        try:
            identity = auth.verify(jar, timeout=15.0)
        except auth.LoginError as exc:
            report.add("muse_login", False, f"stored login did not verify: {exc}")
        else:
            report.add("muse_login", True, f"logged in - {identity.describe()}")
    else:
        report.add(
            "muse_login",
            None,
            f"no usable credentials at {config.cookies_file} ({state}). "
            "Run `museai-acp login` to use real muse.ai; --mock needs none.",
        )
