# B2: A vague brief: the agent asks before searching

## The brief

> We need a rockstar data person who can help us figure out our AI stuff. Should be smart and move fast.

## What happened

1. The agent pauses before searching and asks:
   
     - What specific data technologies or tools are required (e.g., SQL, Python, Spark, etc.)?
     - What level of experience (years) is expected for this role?
     - Is there a required location or can the role be remote?
     - What seniority level (e.g., junior, mid, senior, staff) are you targeting?
     - Are there any specific AI or machine learning domains the candidate should be familiar with?
2. The recruiter answers (scripted):
   
   - *Which role do you mean by 'data person for our AI stuff'?* An engineer who builds machine-learning or LLM-powered features and ships them to production. Pure reporting or BI work does not count.
   - *Which city?* Bengaluru only.
   - *What seniority?* 3 or more years of experience.
   - *Any must-have tools?* No specific tool is required.
3. The draft is ready; the run waits for the recruiter's approval.
4. **Final draft, as approved:**
   
   - Shortlist: P0182, P0015, P0250
   - Provisional: P0247, P0007, P0001, P0232
5. The recruiter approves. Saved through the MCP server as shortlist `38cf5300-b6bc-4ad0-acba-d6ec1b1e2a23` (status `saved`).

## Requirements

| Id | Kind | Category | Requirement |
|---|---|---|---|
| M1 | must | location | Bengaluru |
| M2 | must | years | 3+ years experience |
| M3 | must | skill | Build and ship ML/LLM-powered features |

## Strategy changes

- **S1_expand_terms**: Only one qualified was found despite many usable results, so we should broaden the search with synonyms to capture more potential candidates.
- **S2_meaning**: only 3 qualified after S1_expand_terms (8 new, 8 usable, 70 screened out); searching by meaning, with related skills

## Final shortlist

**1. P0182**, AI Engineer, Bengaluru

- Bengaluru: "Bengaluru" (`city`, rules)
- 3+ years experience: "4" (`years_experience`, rules)
- Build and ship ML/LLM-powered features: "Built a retrieval-augmented support assistant with LangChain, OpenAI APIs and pgvector, cutting ticket volume by 22%." (`jobs[0].description`, rules)

*Meets Bengaluru location ("Bengaluru"), 4 years experience ("4"), and built a retrieval-augmented support assistant with LangChain, OpenAI APIs and pgvector, cutting ticket volume by 22%.*

**2. P0015**, Staff Engineer, ML Systems, Bengaluru

- Bengaluru: "Bengaluru" (`city`, rules)
- 3+ years experience: "13" (`years_experience`, rules)
- Build and ship ML/LLM-powered features: "Built a Rust inference server and hand-tuned CUDA kernels for LLM serving at 50k requests per second." (`jobs[0].description`, rules)

*Meets Bengaluru location ("Bengaluru"), 13 years experience ("13"), and built a Rust inference server and hand‑tuned CUDA kernels for LLM serving at 50k requests per second.*

**3. P0250**, Computer Vision Engineer, Bengaluru

- Bengaluru: "Bengaluru" (`city`, rules)
- 3+ years experience: "6" (`years_experience`, rules)
- Build and ship ML/LLM-powered features: "Built PyTorch models for parcel damage detection and deployed them on edge devices with TensorRT." (`jobs[0].description`, rules)

*Meets Bengaluru location ("Bengaluru"), 6 years experience ("6"), and built PyTorch models for parcel damage detection deployed on edge devices with TensorRT.*

## Provisional (nothing failed; something unconfirmed)

| Profile | Title | Unconfirmed |
|---|---|---|
| P0247 | Data Scientist | Build and ship ML/LLM-powered features |
| P0007 | - | Bengaluru, 3+ years experience, Build and ship ML/LLM-powered features |
| P0001 | - | Bengaluru, 3+ years experience, Build and ship ML/LLM-powered features |
| P0232 | - | Bengaluru, 3+ years experience, Build and ship ML/LLM-powered features |

Not checked (the LLM check limit ran out; not excluded): P0151, P0010, P0050, P0190, P0161, P0070, P0034, P0202, P0028, P0100, P0033, P0051, P0027, P0106, P0156, P0236, P0163, P0092, P0219, P0031, P0246, P0063, P0041, P0065

Assessed 41, excluded 10 (not_found: 10). Stopped: every search strategy has been tried

## Cost

68 trace steps, 0 LLM calls, 10,393 tokens in, 5,696 out, $0.0075.

The full shortlist with every evidence quote and rationale is in `results.json`; every step, with its inputs, outputs, decision, tokens, cost and timing, is in `trace.jsonl`.
