"""上下文管理的纯逻辑：有界摘要、回退状态及工具结果裁剪。"""

from __future__ import annotations

import json
import logging
import re

from .tools import truncate_middle

SUMMARY_LIMIT = 6000
MIN_SUMMARY_CHARS = 200
RESTORED_TAIL_CHARS = 20000
MAX_COMPACTIONS_PER_TURN = 3

log = logging.getLogger(__name__)

_SUMMARY_CALL_RE = re.compile(
    r"""<muse_tool\s+name\s*=\s*(?:"[^"\s][^"]*"|'[^'\s][^']*')\s*>"""
    r"\s*\{(?:(?!</?muse_tool\b).)*?</muse_tool\s*>",
    re.DOTALL | re.IGNORECASE,
)


def clean_summary(text: str) -> str:
    """仅删除完整 JSON 调用；字面标签转义，保留其周围的交接正文。"""
    original_length = len(text)

    def remove_call(match: re.Match[str]) -> str:
        block = match.group()
        body = block[block.index(">") + 1:block.rindex("<")]
        try:
            payload = json.loads(body)
        except json.JSONDecodeError:
            return block
        return "" if isinstance(payload, dict) else block

    text = _SUMMARY_CALL_RE.sub(remove_call, text)
    removed = original_length - len(text)
    if original_length >= 1000 and removed > original_length / 2:
        log.warning("摘要工具块清理删除 %d/%d 字符，超过原文的 50%%", removed, original_length)
    # 实体保留标签含义，同时避免工具解析器将字面提及识别成调用。
    text = re.sub(r"</?muse_tool\b[^>]*>",
                  lambda match: match.group().replace("<", "&lt;").replace(">", "&gt;"),
                  text, flags=re.IGNORECASE)
    return truncate_middle(text.strip(), SUMMARY_LIMIT)


def fallback_summary(first_request: str, latest_request: str, recent_calls: list[str],
                     previous_handoff: str = "") -> str:
    """按字段分配预算。"""
    sections = [
        "原始用户请求：\n" + truncate_middle(first_request, 1400),
        "最近用户请求：\n" + truncate_middle(latest_request, 1000),
        "最近工具调用：\n" + truncate_middle("\n".join(recent_calls), 1000),
        "当前状态与验证：以上为本地记录；请结合紧随其后的工具结果继续验证。",
    ]
    if previous_handoff:
        sections.append("此前交接记录：\n" + truncate_middle(previous_handoff, 800))
    return clean_summary("\n\n".join(sections))


def handoff_message(summary: str) -> str:
    """构造新线程的交接前缀。"""
    return (
        "[CONTEXT HANDOFF]\n这是先前对话压缩后的延续，请保留用户目标与明确要求。\n"
        f"{summary}\n[/CONTEXT HANDOFF]\n\n"
    )


def restored_summary(summary: str, transcript: list, first_request: str,
                     latest_request: str, recent_calls: list[str]) -> str:
    """恢复时共用压缩回退逻辑，并补充最近可见对话。"""
    base = summary or fallback_summary(first_request, latest_request, recent_calls)
    recent, room = [], RESTORED_TAIL_CHARS
    for entry in reversed(transcript):
        if entry["role"] == "call":
            line = "tool call: " + json.dumps(entry["input"], ensure_ascii=False)
        elif entry["role"] == "result":
            line = "tool result: " + truncate_middle(entry["text"], 1000)
        else:
            line = f"{entry['role']}: {entry['text']}"
        line = truncate_middle(line, 6000)
        room -= len(line)
        if room < 0:
            break
        recent.append(line)
    return (truncate_middle(base, SUMMARY_LIMIT) + "\n\nRecent conversation:\n"
            + "\n".join(reversed(recent)))


def truncate_tool_result(text: str, limit: int) -> str:
    """在发送上游前裁剪单条工具结果，保留获取更多内容的说明。"""
    if len(text) <= limit:
        return text
    note = (
        "\n[truncated: tool result exceeded the character limit; "
        "narrow the command to see more.]"
    )
    return truncate_middle(text, max(64, limit - len(note))) + note


_BATCH_NOTE = (
    "\n[truncated: this batch of tool results exceeded the per-message size budget "
    "of the muse.ai transport; request fewer or smaller results at once "
    "to see the rest.]"
)


def _utf8_len(text: str) -> int:
    return len(text.encode("utf-8"))


def clamp_utf8(text: str, max_bytes: int, note: str = "") -> str:
    """Middle-truncate ``text`` so that ``text + note`` fits in ``max_bytes`` UTF-8 bytes."""
    if _utf8_len(text) <= max_bytes:
        return text
    budget = max(0, max_bytes - _utf8_len(note))
    chars = len(text)
    while chars > 0:
        # Scale by the observed bytes-per-char ratio, then tighten until it fits.
        chars = min(chars - 1, int(chars * budget / max(1, _utf8_len(truncate_middle(text, chars)))))
        candidate = truncate_middle(text, max(chars, 0))
        if _utf8_len(candidate) <= budget:
            return candidate + note
    return note[: max(0, max_bytes)]


def fit_results_to_bytes(results: list[str], budget_bytes: int) -> list[str]:
    """Share ``budget_bytes`` fairly across one batch of tool results.

    Small results stay intact; only the ones larger than their fair share are
    truncated, so a single huge read cannot starve the rest of the batch.
    """
    sizes = [_utf8_len(r) for r in results]
    if sum(sizes) <= budget_bytes or not results:
        return list(results)
    remaining_budget = budget_bytes
    remaining = sorted(range(len(results)), key=lambda i: sizes[i])
    shares: dict[int, int] = {}
    while remaining:
        share = remaining_budget // len(remaining)
        index = remaining[0]
        if sizes[index] <= share:
            shares[index] = sizes[index]
            remaining_budget -= sizes[index]
            remaining.pop(0)
            continue
        for index in remaining:
            shares[index] = share
        break
    return [
        result if sizes[i] <= shares[i] else clamp_utf8(result, shares[i], _BATCH_NOTE)
        for i, result in enumerate(results)
    ]
