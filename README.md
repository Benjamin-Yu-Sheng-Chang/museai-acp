# museai-acp (minimal fork)

Use your muse.ai agent from dsh-tui or any other ACP client. Muse gets one local
tool, `bash`, and every command needs your approval.

Fork of [ana52070/museai-acp](https://github.com/ana52070/museai-acp) (MIT).

## Install

```
uv tool install --force --python 3.13 "git+https://github.com/Benjamin-Yu-Sheng-Chang/museai-acp@main"
museai-acp login
```

Then point your ACP client at the `museai-acp` command.

## What Muse can see

- What you type, and text or images you attach.
- Images pasted in Rex: its `rex-clipboard-...png` path is replaced by the picture.
  Other file paths are not opened. Large images are shrunk first (macOS only).
- The output of a bash command, after you approve it.
- Not sent: your folder path, file listings, `AGENTS.md` / `CLAUDE.md`, or the
  contents of linked files. MCP servers offered by the client are ignored.

An approved command runs as you, with no sandbox, so it can read or change anything
you can. Read it before you allow it.

## Modes and approval

| Setting | Values |
| --- | --- |
| `/mode` | `local_coding` (Muse plus bash, default), `cloud_muse` (no local tool) |
| Approval | `ask` (default), `read_only` (bash refused), `auto` (runs without asking) |

Global package installs ask even in `auto`.

Chat commands: `/mode`, `/status`, `/sessions`, `/compact`, `/clear`, `/clear-pool`, `/help`.

## Saved chats

Every chat is logged as it happens to `~/.museai_acp/projects/<folder>/<session-id>.jsonl`,
in Claude Code's transcript format. Logs hold messages, commands and command output, are
readable only by you, and are never deleted automatically. Images are logged as `[image N]`.

To resume in dsh-tui, use `/resume`, or `dsh-tui --backend museai-acp --resume`. Muse gets
a fresh thread with the recent part of the chat (about 20,000 characters), not all of it.

## Usage

`museai-acp usage` prints how much of the weekly limit is used and when it resets, as the
settings page of muse.ai shows it (`--json` for programs). It sends no message to Muse.

## Environment variables

| Variable | Default | Meaning |
| --- | --- | --- |
| `MUSEAI_MODE` | `local_coding` | Starting mode |
| `MUSEAI_APPROVAL_MODE` | `ask` | Starting approval policy |
| `MUSEAI_SHELL_TIMEOUT_SEC` | `120` | Longest a command may run |
| `MUSEAI_SHELL_OUTPUT_LIMIT` | `8000` | Characters of output sent to Muse |
| `MUSEAI_WARM_POOL_SIZE` | `1` | Spare chats kept ready (`0` disables) |
| `MUSEAI_PERSIST_SESSIONS` | `1` | Save chats locally so they can be resumed |
| `MUSEAI_STATE_DIR` | `~/.museai_acp` | Where chats are saved |

`src/museai_acp/config.py` lists the rest.
