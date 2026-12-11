# Recruiter console

A local web console for HireSense: you act as the recruiter, the real agent does the work.

```bash
uv run python ui/serve.py --open     # http://127.0.0.1:8000
```

This starts the HireSense HTTP API, with the MCP profile server as its own process, and
serves the console on the same address. It uses the LLM settings in `.env`: live with a key,
or `LLM_MODE=mock` to try it with no key and no cost.

**What you can do:**
- Write a brief, or start from one of the five sample briefs.
- Answer the clarifying questions when the brief is vague.
- Approve or decline a proposed change to the must-haves, with the scenario comparison
  (who qualifies either way, and what each extra candidate gives up).
- Review the draft: every "met" quotes the profile word for word and names the field;
  provisional candidates show what is still to confirm.
- Give feedback ("Drop P0042", "Rank P0031 lower", "Prefer fintech experience",
  "Make Kubernetes mandatory") and see the shortlist change.
- Approve to save through the MCP server, or reject with a reason.
- Open the trace: every step with its decision, tokens, cost and latency; click a step for
  its full input and output.

Runs started here are remembered in the browser, in the sidebar. The console uses only the
public API, plus two read-only helpers added by `serve.py` (the sample briefs and the
active LLM settings). Profile and model text is always shown as plain text, never as HTML.
