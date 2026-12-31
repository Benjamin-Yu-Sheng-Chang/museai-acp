"""Approval modes, and the commands that need a prompt even in auto mode."""

from __future__ import annotations

import re
import shlex
from enum import StrEnum

_VENV_DIRS = frozenset({".venv", "venv", ".virtualenv", "virtualenv"})
_LOCAL_PIP_FLAGS = ("--require-virtualenv", "--target", "-t", "--prefix", "--root")
_LOCAL_PIP_PREFIXES = ("--target=", "--prefix=", "--root=")
_SYSTEM_PACKAGE_MANAGERS = frozenset({"choco", "winget", "scoop"})


class ApprovalMode(StrEnum):
    """How much autonomy the agent has for privileged operations."""

    ASK = "ask"
    READ_ONLY = "read_only"
    AUTO = "auto"

    @classmethod
    def parse(cls, value: str | None, default: ApprovalMode | None = None) -> ApprovalMode:
        if value:
            normalized = str(value).strip().lower().replace("-", "_")
            for member in cls:
                if member.value == normalized:
                    return member
        return default or cls.ASK


def _basename(token: str) -> str:
    return re.split(r"[\\/]", token)[-1] or token


def _split_segments(command: str) -> list[list[str]]:
    """Split a shell string on unquoted separators into cleaned token lists."""
    lexer = shlex.shlex(command, posix=False, punctuation_chars="|;&\n\r")
    lexer.whitespace_split = True
    lexer.commenters = ""
    try:
        raw_tokens = list(lexer)
    except ValueError:
        raw_tokens = re.split(r"\s+", command.strip())
    segments: list[list[str]] = []
    current: list[str] = []
    for raw in raw_tokens:
        if raw and all(ch in "|;&\n\r" for ch in raw):
            if current:
                segments.append(current)
                current = []
            continue
        cleaned = raw.strip('"').strip("'")
        if cleaned:
            current.append(cleaned)
    if current:
        segments.append(current)
    return segments


def _is_venv_executable(raw_exe: str) -> bool:
    parts = [part.lower() for part in re.split(r"[\\/]", raw_exe) if part]
    return any(part in _VENV_DIRS for part in parts[:-1])


def _pip_install_is_local(raw_exe: str, args: list[str]) -> bool:
    lower_args = [arg.lower() for arg in args]
    if _is_venv_executable(raw_exe) and "--system" not in lower_args:
        return True
    return any(
        arg in _LOCAL_PIP_FLAGS or arg.startswith(_LOCAL_PIP_PREFIXES)
        for arg in lower_args
    )


def _positional_args(args: list[str]) -> list[str]:
    return [arg.lower() for arg in args if not arg.startswith("-")]


def _segment_global_mutation_reason(tokens: list[str]) -> str | None:
    raw_exe = tokens[0]
    name = re.sub(r"\.(?:exe|cmd|bat|ps1)$", "", _basename(raw_exe).lower())
    args = tokens[1:]
    lower_args = [arg.lower() for arg in args]
    positional = _positional_args(args)

    if re.fullmatch(r"pip(?:\d+(?:\.\d+)*)?", name):
        if positional[:1] == ["install"] and not _pip_install_is_local(raw_exe, args):
            return (
                "global Python package installation (`pip install`) modifies the "
                "environment outside the workspace and cannot be easily rolled back"
            )
        return None

    if re.fullmatch(r"(?:python(?:\d+(?:\.\d+)*)?|py)", name):
        for index, arg in enumerate(args):
            lower_arg = arg.lower()
            if lower_arg == "-m" and index + 1 < len(args):
                module = args[index + 1].lower()
                rest = args[index + 2:]
            elif lower_arg.startswith("-m") and len(lower_arg) > 2:
                module = lower_arg[2:]
                rest = args[index + 1:]
            else:
                continue
            if (
                (module == "pip" or module.startswith("pip."))
                and _positional_args(rest)[:1] == ["install"]
                and not _pip_install_is_local(raw_exe, rest)
            ):
                return (
                    "global Python package installation (`python -m pip install`) modifies "
                    "the environment outside the workspace and cannot be easily rolled back"
                )
            break
        return None

    if name == "uv":
        if positional[:2] == ["pip", "install"] and "--system" in lower_args:
            return (
                "global Python package installation (`uv pip install --system`) modifies "
                "the environment outside the workspace and cannot be easily rolled back"
            )
        return None

    if name == "npm":
        if positional[:1] and positional[0] in {"install", "i", "add"} and (
            "-g" in args
            or "--global" in lower_args
            or "--location=global" in lower_args
            or any(
                lower_args[i] == "--location" and i + 1 < len(lower_args) and lower_args[i + 1] == "global"
                for i in range(len(lower_args))
            )
        ):
            return (
                "global npm package installation (`npm install -g`) modifies the "
                "environment outside the workspace and cannot be easily rolled back"
            )
        return None

    if name == "pnpm":
        if positional[:1] and positional[0] in {"install", "i", "add"} and (
            "-g" in args or "--global" in lower_args
        ):
            return (
                "global pnpm package installation modifies the environment outside "
                "the workspace and cannot be easily rolled back"
            )
        return None

    if name == "yarn":
        if positional[:2] == ["global", "add"]:
            return (
                "global yarn package installation modifies the environment outside "
                "the workspace and cannot be easily rolled back"
            )
        return None

    if name in _SYSTEM_PACKAGE_MANAGERS and positional[:1] == ["install"]:
        return (
            f"system package installation (`{name} install`) modifies the global "
            "environment and cannot be easily rolled back"
        )

    return None


def global_env_mutation_reason(command: str) -> str | None:
    """Return an explanation if *command* modifies the global Python/Node/OS environment."""
    if not command or not command.strip():
        return None
    for segment in _split_segments(command):
        if reason := _segment_global_mutation_reason(segment):
            return reason
    return None
