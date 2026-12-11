# B3: Feedback asks for a new must-have: proposed, compared, approved

## The brief

> Engineering manager for payments platform, Pune or remote India. Must have 8+ years total with at least 2 years managing a team of 5+. Must know Go or Java and PCI-DSS compliance. Nice to have: fintech background, experience with Kubernetes. Should have hired engineers before.

## What happened

1. The draft is ready; the run waits for the recruiter's approval.
2. **Draft before feedback:**
   
   - Shortlist: P0080, P0094, P0170, P0160, P0116
   - Provisional: P0206, P0056, P0099, P0011, P0122, P0001, P0007, P0232
3. The recruiter gives feedback: *"These look reasonable, but I'd really like people who have run payments services on Kubernetes. Make Kubernetes mandatory."*
4. The agent pauses for the recruiter: **make 'Kubernetes experience' a must-have** (proposed by feedback, would qualify 0 more). Reason: the recruiter asked: These look reasonable, but I'd really like people who have run payments services on Kubernetes. Make Kubernetes mandatory.
5. Read by the llm as: propose_must P2.
6. **Scenario comparison for 'Kubernetes experience':**
   
   | Scenario | Qualified | Provisional |
   |---|---|---|
   | A: 'Kubernetes experience' as a must-have | 1: P0080 | 13 |
   | B: 'Kubernetes experience' as a preference | 6: P0133, P0160, P0170, P0080, P0094, P0116 | 8 |
   
   - P0133 gives up 'Kubernetes experience' (not_met, not_found)
   - P0160 gives up 'Kubernetes experience' (not_met, not_found)
   - P0170 gives up 'Kubernetes experience' (unknown)
   - P0094 gives up 'Kubernetes experience' (not_met, not_found)
   - P0116 gives up 'Kubernetes experience' (not_met, not_found)
7. The recruiter approves the proposed change.
8. The draft is ready; the run waits for the recruiter's approval.
9. **Final draft, as approved:**
   
   - Shortlist: P0080
   - Provisional: P0170, P0198, P0063, P0001, P0007, P0232
10. The recruiter approves. Saved through the MCP server as shortlist `adc2c778-7d11-4cb1-ac1f-71cd8ffbbdc8` (status `saved`).

## Requirements

| Id | Kind | Category | Requirement |
|---|---|---|---|
| M1 | must | location | Location: Pune or remote India |
| M2 | must | years | Total experience >=8 years |
| M3 | must | other | 2+ years managing a team of 5+ |
| M4 | must | skill | Proficiency in Go or Java |
| M5 | must | skill | PCI-DSS compliance knowledge |
| P1 | preference | industry | Fintech background |
| P3 | preference | skill | Hiring experience |
| I1 | inferred | industry | Payments platform experience |
| P2 | must | skill | Kubernetes experience |

## Strategy changes

- **S1_expand_terms**: The strict search still yields only one qualified candidate despite full usable pages, so expanding with synonyms should broaden the pool.
- **S2_meaning**: Only one qualified candidate after expanding terms, so we need a broader meaning-based search to increase the qualified pool.

## Final shortlist

**1. P0080**, Engineering Manager, Pune

- Location: Pune or remote India: "Pune" (`city`, rules)
- Total experience >=8 years: "12" (`years_experience`, rules)
- 2+ years managing a team of 5+: "Managed a team of 9 engineers building the card payments platform in Java." (`jobs[0].description`, rules)
- Proficiency in Go or Java: "Managed a team of 9 engineers building the card payments platform in Java." (`jobs[0].description`, rules)
- PCI-DSS compliance knowledge: "Led PCI-DSS Level 1 certification and quarterly audits." (`jobs[0].description`, rules)
- Kubernetes experience: "Built loan disbursement services in Java and Spring Boot on Kubernetes." (`jobs[1].description`, rules)
- Preferences met: Fintech background, Hiring experience, Payments platform experience

*All required criteria are met: location "Pune", experience "12" years, team "Managed a team of 9 engineers building the card payments platform in Java.", Java proficiency, PCI-DSS knowledge, Kubernetes experience.*

## Provisional (nothing failed; something unconfirmed)

| Profile | Title | Unconfirmed |
|---|---|---|
| P0170 | Engineering Manager | Kubernetes experience |
| P0198 | Senior Java Developer | 2+ years managing a team of 5+, PCI-DSS compliance knowledge, Kubernetes experience |
| P0063 | Solutions Consultant | 2+ years managing a team of 5+, PCI-DSS compliance knowledge, Kubernetes experience |
| P0001 | - | Location: Pune or remote India, Total experience >=8 years, 2+ years managing a team of 5+, Proficiency in Go or Java, PCI-DSS compliance knowledge, Kubernetes experience |
| P0007 | - | Location: Pune or remote India, Total experience >=8 years, 2+ years managing a team of 5+, Proficiency in Go or Java, PCI-DSS compliance knowledge, Kubernetes experience |
| P0232 | - | Location: Pune or remote India, Total experience >=8 years, 2+ years managing a team of 5+, Proficiency in Go or Java, PCI-DSS compliance knowledge, Kubernetes experience |

Not checked (the LLM check limit ran out; not excluded): P0056, P0133, P0160, P0011, P0206, P0094, P0099, P0122, P0116, P0043, P0119, P0162, P0060, P0121, P0108, P0038, P0164, P0142, P0062, P0204, P0125, P0235, P0079, P0058, P0217, P0157, P0107, P0073, P0051, P0025, P0037, P0175, P0014, P0057, P0145, P0071, P0143, P0159, P0113, P0109, P0237, P0092, P0112, P0236, P0229, P0104, P0176, P0167, P0029, P0151, P0134, P0086, P0005, P0233, P0105, P0179, P0085, P0013, P0187, P0205, P0053, P0096, P0097, P0008, P0135, P0169, P0123, P0153, P0197, P0172, P0054, P0203, P0150

Assessed 92, excluded 12 (not_found: 30). Stopped: every search strategy has been tried

## Cost

133 trace steps, 0 LLM calls, 18,337 tokens in, 13,791 out, $0.0158.

The full shortlist with every evidence quote and rationale is in `results.json`; every step, with its inputs, outputs, decision, tokens, cost and timing, is in `trace.jsonl`.
