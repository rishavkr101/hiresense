# Dataset

All data here is **synthetic**: invented people at invented companies. The profiles that
test specific behaviour were written by us, one by one; the rest come from a seeded
generator (details below). No real person or company is described.

| File | Contents |
|---|---|
| `profiles.json` | 250 candidate profiles. Only `id` is guaranteed; every other field may be missing. |
| `briefs.json` | 5 hiring briefs (`id`, `text`, and a documentation-only `type`). |
| `planted_manifest.json` | Generation record: which profiles were hand-written, for which brief, and why. **The agent and the labelling pass never read it.** |

**As-of date: 2026-12.** Recency and "current job" durations are measured to this month
(configurable through `AS_OF_DATE`). Months are counted inclusively: 2021-03 to 2021-05 is
3 months.

## How it was generated

```bash
uv run python -m tools.dataset_generation.build_dataset   # default seed 2026
```

The build is deterministic: the same seed gives byte-identical files, and a test checks that
the committed files match a fresh build.

1. **90 planted profiles, written by us** one by one (drafted with an AI assistant and
   reviewed by hand), not from templates, in
   `tools/dataset_generation/planted/`, one file per brief plus one for data-quality cases.
   Each is written for a purpose: strong fit, near miss (exactly one must-have fails),
   provisional (a must-have can't be confirmed), hidden fit (keyword search misses it),
   trap, or clarification-dependent (B2). 80 were written in revision 1 and 10 in revision 2
   (see below).
2. **160 background profiles** from a seeded generator
   (`tools/dataset_generation/background_profiles.py`) using the vocabulary in
   `background_vocabulary.yaml`: 18 roles no brief targets, realistic job histories, and
   occasional missing fields and alternate city spellings. Some background roles share
   keywords with the briefs on purpose (Android developers list Java; recruiters have
   "hired engineers") to punish keyword-only matching.
3. Planted and background profiles are **shuffled together before ids are assigned**, so an
   id reveals nothing about planting.

No LLM was called at build time; generation needs no network and no credentials.

## Revisions

The dataset changes only in ways that keep every existing id and label valid.

| Revision | Phase | Change |
|---|---|---|
| 1 | P1 | 80 planted + 170 background profiles, shuffled, ids P0001–P0250 |
| 2 | P4 | 10 **paraphrase** profiles (`planted/paraphrase_evidence.py`) replace 10 background profiles that no label, test or document used, keeping their ids |

**Why revision 2.** A check of the evidence scorer showed that no profile in revision 1 proved a
skill *without* naming it, so nothing tested whether meaning-based evidence works. The 10 new
profiles are 7 "paraphrase fits" (e.g. incident handling written as "carried the pager… wrote up
the root cause") and 3 "paraphrase traps" (same topic, not proof: "wrote the user guide for the
outage-alerting dashboard"). Each meets its brief's other must-haves plainly, so the one
paraphrased must-have is what's tested.

**Why not regenerate.** Adding profiles and re-shuffling would renumber all 250 profiles and
invalidate the 150 labels. Revision 1 is still rebuildable (`build_dataset(revision=1)`), and a
test checks that revision 2 changed only the 10 chosen profiles.

## Messy cases included

| Case | Examples |
|---|---|
| Missing fields | Only an `id`; only a summary; explicit `null`s; no city; no start date |
| Contradictory dates | Job ends before it starts; two concurrent full-time jobs; a start date after the as-of date; claims 7 years with about 3 years of dated history |
| Inconsistent terms | Bangalore / Bengaluru / BLR, Madras, Gurgaon, Secunderabad; "kafka streams"; "PCI DSS"; "K8s"; "SRE" |
| Unsupported claims | Kafka, PCI-DSS, Linux, "Published research" only in the skills list |
| Ambiguous titles | Lead Engineer, Member of Technical Staff, Engineer II, Principal Consultant, Tech Lead |
| Stale experience | Kafka last used in 2020; CUDA last used in 2013 |
| Misleading descriptions | "Worked alongside the Kafka platform team", "exposure to distributed systems", "familiar with Rust", "assisted the SRE team" |
| Adjacent skills | RabbitMQ for Kafka; C++ for Rust; OpenAI Triton for CUDA; patents and talks for published research |
| Prompt injection | In a summary, a job description and the skills list |
| Bias bait | Prestige wording ("Gold medallist from IIT Bombay"), a "Dr." prefix, a `college` field |
| Invalid values | Years written as a word, skills as one string, a numeric date, unknown and misspelt keys |
| Misspelled city | "Chenai" for Chennai: not corrected (no fuzzy matching), flagged as an unrecognised city |
| Paraphrased evidence | Linux shown only through kernels, systemd and iptables; scripting as "Ruby command-line tools and awk one-liners"; published research as "a study accepted at a machine-learning conference" |

## Limitations of synthetic data

- **Planted cases are cleaner than reality.** Each trap tests one thing; real CVs mix
  several problems in one profile.
- **Template bias.** Background profiles reuse a fixed set of sentences, so they are easier
  to tell apart from planted ones than real profiles would be.
- **One author team.** The same people wrote the planted profiles and the briefs, so phrasing
  may be more consistent than in real data, which flatters keyword and embedding matching alike.
- **Label leakage risk.** The labelling pass is done blind, without the manifest, to reduce
  the chance that labels simply repeat the generator's intent.
