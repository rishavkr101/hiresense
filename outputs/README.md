# Final outputs

One live run per brief, on `openai/gpt-oss-120b` served by Groq through OpenRouter. All five
together cost about $0.05. Each run goes through the HTTP API and uses the real MCP profile
server as a separate process. Each brief shows off a different required behaviour. They
were made with these settings in `.env` (plus the OpenRouter key in `LLM_API_KEY`):

```
LLM_PROVIDER=openai_compatible
LLM_BASE_URL=https://openrouter.ai/api/v1
LLM_MODEL=openai/gpt-oss-120b
LLM_PROVIDER_ORDER=Groq
```

```
uv run python -m tools.generate_final_outputs --live
```

To reproduce them with no API key, using the recorded LLM replies in `recordings/llm/`
(same provider and model settings, `LLM_API_KEY` left empty):

```
uv run python -m tools.generate_final_outputs --replay --output-dir /tmp/replayed
```

Each brief's folder has:

| File | What's in it |
|---|---|
| `summary.md` | What happened, step by step, in words. The requirements, every strategy change, the final shortlist with the quoted evidence for each must-have, the provisional list, the problems recovered from, and the cost. |
| `results.json` | The results as `GET /runs/{id}/results` returns them |
| `trace.jsonl` | Every step of the run: action, decision, inputs, outputs, tokens, cost and latency |

## Where each required behaviour is shown

| Behaviour | Brief | Where to look |
|---|---|---|
| Asks before searching when the brief is vague | **B2** ("rockstar data person… our AI stuff") | `B2/summary.md`, step 1: the questions; step 2: the recruiter's answers. The trace shows `ask_clarification`, then a second `parse_brief`. |
| Changes strategy when results are thin | **B4** (hard to fill), **B2** | "Strategy changes" in each summary: the rung chosen and the planner's reason. Trace: `revise_strategy` steps. |
| Hard-to-fill scenario comparison | **B4** | `B4/summary.md`: the agent proposes making "published research" a preference. Scenario A (as written) is compared with scenario B (relaxed), naming who gains and what each gives up. The recruiter approves before anything changes. |
| Recruiter feedback changes the shortlist | **B1** | `B1/summary.md`: "drop this person, prefer product companies". It shows how the feedback was read, then the shortlist before and after. |
| A new must-have, only with approval | **B3** | `B3/summary.md`: "make Kubernetes mandatory" becomes a proposal, with a scenario comparison, and takes effect only once approved. |
| Recovering from a tool failure | **B5** | `B5/summary.md`: one `read_profile` call is made to fail on purpose. It's retried, and the trace shows `attempts: 2`. The same approval is then sent twice with one Idempotency-Key, and the second gets the stored response: nothing is saved twice. |
| Saving needs the recruiter's approval | all | Each run ends `saved` only after `POST /runs/{id}/approve`. The approval token is created and checked inside the MCP server, and shows as `[redacted]` in the trace. |
| Evidence you can check | all | Every "met" in a summary quotes the profile word for word, and names the field it came from. |
