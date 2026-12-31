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
- Every upstream message spends the user's muse.ai quota. Do not add hidden turns.
  The completion probe runs only after tool use, or when a reply promises work or
  ends at a colon.
- An idle warm pool refills once, then waits for the next session.
- `prompts.py` must stay ASCII (a test checks this).

## Tests

- `python -m pytest -q` (needs the `dev` extra). `test_npm_*`, `test_web_fetch.py` and
  `test_mcp_hub.py` bind local ports, so they fail in a sandbox that forbids that.
