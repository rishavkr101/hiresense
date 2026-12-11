# B5: Failure recovery: a tool failure is retried, a duplicate is replayed

## The brief

> Site Reliability Engineer, Chennai, 3+ years. Open to candidates from backend, DevOps, or systems admin backgrounds who have strong Linux, scripting, and incident-handling experience, even without the SRE title.

## What happened

1. Injected for this demonstration: the next `read_profile` call to the MCP server fails as if it timed out.
2. The agent pauses for the recruiter: **make 'Relevant background' a preference** (proposed by agent, would qualify 2 more). Reason: With only 2 qualified candidates and no further search strategies, making the 'Relevant background' requirement a preference could add 2 more qualified people, likely without compromising the core role.
3. **Scenario comparison for 'Relevant background':**
   
   | Scenario | Qualified | Provisional |
   |---|---|---|
   | A: 'Relevant background' as a must-have | 7: P0172, P0222, P0132, P0110, P0126, P0101, P0019 | 28 |
   | B: 'Relevant background' as a preference | 9: P0172, P0193, P0222, P0064, P0132, P0110, P0126, P0101, P0019 | 26 |
   
   - P0193 gives up 'Relevant background' (unknown)
   - P0064 gives up 'Relevant background' (unknown)
4. The recruiter declines the proposed change.
5. The draft is ready; the run waits for the recruiter's approval.
6. Injected failures that fired: 1. See the retried `read_profile` step in the trace (`attempts: 2`).
7. **Final draft, as approved:**
   
   - Shortlist: P0101, P0019, P0126, P0222, P0172
   - Provisional: P0137, P0020, P0130, P0131, P0001, P0007, P0232
8. The recruiter approves. Saved through the MCP server as shortlist `a97c4a06-22d2-444f-a62f-89977950853b` (status `saved`).
9. The same approval is sent again with the same Idempotency-Key: HTTP 200, `Idempotent-Replayed: true`, same shortlist `a97c4a06-22d2-444f-a62f-89977950853b`. Nothing ran or was saved twice.

## Requirements

| Id | Kind | Category | Requirement |
|---|---|---|---|
| M1 | must | location | Location: Chennai |
| M2 | must | years | 3+ years experience |
| M3 | must | other | Relevant background |
| M4 | must | skill | Linux |
| M5 | must | skill | Scripting |
| M6 | must | skill | Incident handling |

## Strategy changes

- **S1_expand_terms**: Only one qualified was found despite many usable candidates, so we should broaden the search with synonyms to increase qualified hits.
- **S2_meaning**: only 2 qualified after S1_expand_terms (12 new, 12 usable, 61 screened out); searching by meaning, with related skills

## Final shortlist

**1. P0101**, Systems Administrator, Chennai

- Location: Chennai: "Chennai" (`city`, rules)
- 3+ years experience: "7" (`years_experience`, rules)
- Relevant background: "Systems Administrator" (`jobs[0].title`, llm_second_opinion)
- Linux: "Patched kernels, wrote systemd units and maintained iptables rules across 300 bare-metal servers." (`jobs[0].description`, llm_second_opinion)
- Scripting: "Wrote Python scripts to rotate logs and clean full disks." (`jobs[0].description`, rules)
- Incident handling: "First responder for production incidents and author of the incident reviews." (`jobs[0].description`, rules)

*All must‑haves met: 7 years experience ("7"), Linux admin ("Patched kernels, wrote systemd units and maintained iptables rules across 300 bare-metal servers."), Python scripting ("Wrote Python scripts to rotate logs and clean full disks."), incident response ("First responder for production incidents and author of the incident reviews.")*

**2. P0019**, DevOps Engineer, Chennai

- Location: Chennai: "Chennai" (`city`, rules)
- 3+ years experience: "5" (`years_experience`, rules)
- Relevant background: "DevOps Engineer" (`jobs[0].title`, rules)
- Linux: "Ran the on-call rotation for 40 Linux hosts;" (`jobs[0].description`, rules)
- Scripting: "wrote Python and Bash automation;" (`jobs[0].description`, rules)
- Incident handling: "Ran the on-call rotation for 40 Linux hosts;" (`jobs[0].description`, rules)

*All must‑haves met: 5 years experience ("5"), Linux on‑call for 40 hosts ("Ran the on-call rotation for 40 Linux hosts;"), scripting ("wrote Python and Bash automation;"), incident handling (same evidence as Linux).*

**3. P0126**, Backend Engineer, Chennai

- Location: Chennai: "Chennai" (`city`, rules)
- 3+ years experience: "6" (`years_experience`, rules)
- Relevant background: "Backend Engineer" (`jobs[0].title`, rules)
- Linux: "diagnosed production incidents on Linux with strace and perf;" (`jobs[0].description`, rules)
- Scripting: "wrote Go and shell tooling to automate rollbacks." (`jobs[0].description`, rules)
- Incident handling: "Primary on-call for the checkout service;" (`jobs[0].description`, rules)

*All must‑haves met: 6 years experience ("6"), Linux troubleshooting ("diagnosed production incidents on Linux with strace and perf;"), scripting ("wrote Go and shell tooling to automate rollbacks."), on‑call role ("Primary on-call for the checkout service;").*

**4. P0222**, Systems Administrator, Chennai

- Location: Chennai: "Madras" (`city`, rules)
- 3+ years experience: "9" (`years_experience`, rules)
- Relevant background: "Administered 300 RHEL servers with Ansible and Bash scripting; incident commander for data-centre outages." (`jobs[0].description`, llm_second_opinion)
- Linux: "Administered 300 RHEL servers with Ansible and Bash scripting;" (`jobs[0].description`, rules)
- Scripting: "Administered 300 RHEL servers with Ansible and Bash scripting;" (`jobs[0].description`, rules)
- Incident handling: "incident commander for data-centre outages." (`jobs[0].description`, rules)

*All must‑haves met: 9 years experience ("9"), Linux admin ("Administered 300 RHEL servers with Ansible and Bash scripting;"), scripting (same evidence), incident commander ("incident commander for data-centre outages.").*

**5. P0172**, Senior Site Reliability Engineer, Chennai

- Location: Chennai: "Chennai" (`city`, rules)
- 3+ years experience: "8" (`years_experience`, rules)
- Relevant background: "Lead incident management for a hosting platform serving 50k customers; built Linux capacity tooling in Python; cut MTTR by 45%." (`jobs[0].description`, llm_second_opinion)
- Linux: "built Linux capacity tooling in Python;" (`jobs[0].description`, rules)
- Scripting: "built Linux capacity tooling in Python;" (`jobs[0].description`, rules)
- Incident handling: "Lead incident management for a hosting platform serving 50k customers;" (`jobs[0].description`, rules)

*All must‑haves met: 8 years experience ("8"), Linux tooling ("built Linux capacity tooling in Python;"), scripting (same evidence), incident leadership ("Lead incident management for a hosting platform serving 50k customers;").*

## Provisional (nothing failed; something unconfirmed)

| Profile | Title | Unconfirmed |
|---|---|---|
| P0137 | Systems Engineer | 3+ years experience |
| P0020 | Backend Engineer | Incident handling |
| P0130 | DevOps Engineer | Linux |
| P0131 | Systems Engineer | Incident handling |
| P0001 | - | Location: Chennai, 3+ years experience, Relevant background, Linux, Scripting, Incident handling |
| P0007 | - | Location: Chennai, 3+ years experience, Relevant background, Linux, Scripting, Incident handling |
| P0232 | - | Location: Chennai, 3+ years experience, Relevant background, Linux, Scripting, Incident handling |

Not checked (the LLM check limit ran out; not excluded): P0193, P0049, P0064, P0227, P0226, P0006, P0205, P0234, P0005, P0012, P0043, P0198, P0157, P0022, P0106, P0104, P0025, P0127, P0138, P0099, P0170

Assessed 39, excluded 4 (not_found: 7, weak_wording: 3). Stopped: every search strategy has been tried

## Recovered problems

- step 4 `read_profile`: read P0184 (after 2 attempts)

## Cost

57 trace steps, 0 LLM calls, 10,985 tokens in, 8,181 out, $0.0094.

The full shortlist with every evidence quote and rationale is in `results.json`; every step, with its inputs, outputs, decision, tokens, cost and timing, is in `trace.jsonl`.
