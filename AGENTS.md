# museai-acp (personal fork)

ACP adapter that lets dsh-tui (and other ACP clients) talk to muse.ai.
Fork of https://github.com/ana52070/museai-acp.

## Git

- Commit and push directly to `main` on
  https://github.com/Benjamin-Yu-Sheng-Chang/museai-acp. No feature branch or PR needed.
- Run the tests before pushing. Never push to the `ana52070` upstream.

## Behaviour to preserve

- Replies must be plain text: the client is a terminal. `PLAIN_TEXT_RULES` in
  `src/museai_acp/prompts.py` applies to both modes, and `src/museai_acp/widgets.py`
  removes any `[[hatch_widget:...]]` marker that still appears.
- `bash` is the only local tool, and every command asks unless the user picked `auto`.
  Do not add tools, auto-approved commands or an "always allow" option.
- Never send the folder path, file listings, project instruction files or the contents
  of linked files to muse.ai. `tests/test_bash_only.py` checks this.
- `images.py` may open only image blocks from the client and Rex's own
  `rex-clipboard-<uuid>` paste files. Do not widen it to other paths.
- dsh-tui sends an `@path` image as a block and also leaves the path in the text.
  Each picture must reach Muse once (`match_mentions` in `images.py`).
- Every upstream message spends the user's muse.ai quota. Do not add hidden turns
  (nudges, completion probes).
- An idle warm pool refills once, then waits for the next session.
- Chats are logged to `~/.museai_acp/projects/<folder>/<id>.jsonl` in Claude Code's
  format (`session_store.py`), appended as things happen so a killed pane loses nothing.
  Keep the format readable by Claude tools, and never delete or trim logs.
- `usage.py` calls the server action behind muse.ai's settings page. It only reads. Its id
  changes with muse.ai's releases, so it is looked up in the page's scripts, never hard-coded.
- `prompts.py` must stay ASCII (a test checks this).

## Tests

- `python -m pytest -q` (needs the `dev` extra). `test_npm_*` binds
  local ports, so it fails in a sandbox that forbids that.
