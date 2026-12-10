# Design decisions

Short records of the choices that shaped the system: what was decided, why, and what was
given up. The engineering note draws on these.

---

## D1. City matching: exact names and aliases only, no fuzzy matching

**Decision.** A profile's city is matched against a list of canonical names and aliases
(`config/cities.yaml`: "Bangalore", "BLR" → Bengaluru). A spelling not on the list is kept
as written and flagged `UNRECOGNISED_CITY`; it is never corrected.

**Why.** Every fuzzy rule needs a closeness threshold, and short city names sit within one
or two edits of other real cities (Raipur/Jaipur, Delhi/Dehri). A wrong correction could
shortlist someone from the wrong city, which is worse than not correcting at all.

**Consequence.** A typo ("Chenai") can't match "Chennai", so the location check must treat
an unrecognised city as **unknown**, never **not met**. The candidate goes to provisional
review, where a recruiter sees the flag, instead of being silently excluded. The planted
profile P0049 tests this.

**At scale.** An Elasticsearch `fuzzy` query on the city field (edit-distance matching
through a Levenshtein automaton over the term dictionary, fast at millions of terms), or
better, geocoding cities to coordinates at ingest and filtering with `geo_distance`, which
also handles suburbs ("Whitefield" is in Bengaluru) that no name list matches.

---

## D2. Our own search tokenizer

**Decision.** All search text, profiles and queries alike, is cut into tokens by our own
`SearchTokenizer` (`src/hiresense/retrieval/text_tokenizer.py`, vocabulary in
`config/search_vocabulary.yaml`). The tokenizer bundled with the BM25 library is not used.

**Why.** A tokenizer cuts text into the pieces a search engine compares. If it damages a
word, that word can never be found, however good the scoring. General-purpose tokenizers,
including the one bundled with `bm25s`, keep only runs of **two or more letters or
digits** and throw every symbol away. That is fine for plain English and wrong for tech
vocabulary:

| Written in a profile | Generic tokenizer | Problem |
|---|---|---|
| `C++` | *(deleted)*: "C" is one letter and "++" are symbols | C++ can never be searched; the B4 relaxed scenario (C++ instead of Rust) becomes invisible to keyword search |
| `C#` | *(deleted)* | Same for C# |
| `PCI-DSS` | `pci`, `dss` | "PCI DSS", "PCI-DSS" and "PCIDSS" don't line up as one term |
| `on-call` | `on`, `call` | "call" matches "API calls" and "call centre" |
| `.NET`, `Node.js` | `net`, `node`, `js` | "net" matches unrelated text |

Our tokenizer:
1. lowercases;
2. rewrites spelling variants to one form ("PCI DSS" → `pci-dss`, "oncall" → `on-call`);
3. keeps protected terms whole (`c++`, `c#`, `.net`, `node.js`, `ci/cd`);
4. keeps hyphenated compounds together (`event-driven`);
5. drops stop words and single characters;
6. folds simple plurals ("incidents" → "incident").

The same tokenizer must process both profiles and queries; otherwise a query token the
index never stored matches nothing. Owning one tokenizer guarantees that, and the vocabulary
lives in YAML, so adding a term needs no code change.

---

## D3. BM25 maths from `bm25s`, behind our own class

**Decision.** Keyword scoring uses the `bm25s` library (NumPy-based, actively maintained),
wrapped in `KeywordIndex`. It is the only module that imports `bm25s`.

**Why.** The scoring maths is the error-prone part and `bm25s` has it tested and fast; the
domain-specific part, the tokenizer, is ours (D2). Checked before adopting: its only
required dependency is NumPy; it accepts pre-tokenized input; it handles query words absent
from the index without error.

**Handled.** `bm25s` fills the top k with zero-score documents; the wrapper drops them, so
a profile sharing no term never looks like a keyword hit. It ships no type information, so
strict mypy has one exception for it. Swapping the backend (e.g. for Elasticsearch/OpenSearch
at scale) touches one file.

---

## D4. Hybrid retrieval: BM25 + embeddings, fused by reciprocal rank fusion

**Decision.** Retrieval runs keyword search (BM25 over whole profiles) and semantic search
(all-MiniLM-L6-v2 embeddings over individual sentences, via `fastembed`, on CPU, no
credentials) and fuses the two rankings with RRF: each list contributes `1 / (60 + rank)`.

**Why.** Each search misses what the other catches. BM25 finds exact rare terms ("PCI-DSS",
"CUDA") but misses different wording; embeddings find "ran the on-call rotation" for
"incident handling" but blur exact terms. RRF combines ranks, not scores, so BM25 scores and
cosine similarities need no calibration against each other.

Semantic search works on sentences, not whole profiles: a profile's score is the average,
over the query's parts (one per must-have), of its best-matching sentence. That rewards
covering every must-have, and the matched sentence becomes evidence the scorer can quote.

**Measured** (tune labels only; `reports/retrieval.md`): with must-haves as the query,
hybrid reaches recall@20 0.93 and recall@50 0.96, against 0.89/0.96 for keyword alone and
0.80/0.93 for semantic alone.

---

## D5. Exact vector search by default, HNSW switchable

**Decision.** `VECTOR_INDEX=flat` (FAISS `IndexFlatIP`, exact) is the default;
`VECTOR_INDEX=hnsw` switches to an approximate graph index.

**Why.** At ~3,200 sentence vectors exact search takes about 10 ms and never misses a
neighbour. HNSW is the 10-million-profile answer; measured here, it agrees with exact search
on 87% of the top 20, which is the recall cost of approximation (tunable with `ef_search`).

---

## D6. Retrieval ranks; it never filters, and sparse profiles get their own route

**Decision.** Retrieval does not filter on city or years and does not decide who qualifies;
that is the evidence scorer's and the agent's job, where "unknown never excludes" applies.
Profiles with too little text to be found by any search (fewer than 10 searchable tokens,
e.g. only "Experienced professional open to new opportunities.") are listed as
**sparse profiles** for the agent to route to provisional review.

**Why.** A near-empty profile can't fail a must-have, so it is labelled provisional; but no
search can surface it. Without a separate route it would vanish silently.

---

## D7. Synonym expansion is a fallback strategy, not a default

**Decision.** `config/skill_aliases.yaml` holds true synonym groups (Kafka ↔ Confluent;
Kubernetes ↔ K8s). Adding them to a keyword query is strategy S1, used when results are
thin. Adjacent skills (RabbitMQ for Kafka, C++ for Rust) are deliberately not aliases.

**Why.** Measured on the tune labels, expansion improves the ordering of the top 10 (keyword
nDCG@10 0.51 → 0.61) but adds broad terms (B1's "distributed systems" group brings in
"microservices"), which lowers keyword recall@50 (0.96 → 0.89). It helps when the plain
query finds too little, and costs precision otherwise.
