# How the answer key was made

## Files

| File | What it is |
|---|---|
| `RUBRIC.md` | The rules every label follows |
| `reference_requirements.yaml` | The fixed must-haves per brief, and the scripted answers that make B2 labelable |
| `labelling_batch.json` | Which 30 profiles per brief were labelled, and why each was chosen |
| `labels.jsonl` | **The answer key**: 160 labels (150 first pass + 10 added), each with a `tune` or `holdout` split |
| `MANIFEST_AGREEMENT.md` | The blind labels compared with what each planted profile was designed to test, plus the 20-label spot-check list |

## Process

1. **Rubric and must-haves written first,** before any retrieval, scoring or agent code
   existed, so the labels could not be shaped to fit a system.
2. **Selection** (`tools/labelling/select_profiles.py`, seed 2026). For each brief:
   - every profile planted for that brief;
   - two data-quality profiles and two random background profiles;
   - "lookalikes" to make 30: the profiles sharing the most keywords with the brief, so
     "not qualified" labels are realistic near misses.
3. **Blind labelling.** One fresh AI-assistant session per brief received only `RUBRIC.md` and a
   packet holding the brief, its must-haves and the 30 profiles in shuffled order. It never
   saw the planted manifest, the selection reasons, the project code or the other briefs'
   labels.
4. **Mechanical checks** (`tools/labelling/finalize_labels.py`, using
   `hiresense.evaluation.ReferenceLabelChecker`):
   - every quote is an exact substring of the raw field it cites;
   - there is one verdict per must-have;
   - each grade follows from its verdicts.

   All 150 labels pass.
5. **Split.** One third of each (brief, grade) group is held out, giving 50 holdout labels.
   The holdout is used once, for the final evaluation.
6. **Comparison with the manifest** (`MANIFEST_AGREEMENT.md`) was done only after labelling.

## Labels added later (dataset revision 2)

Ten "paraphrase" profiles were added in P4 (`data/DATASET.md`, Revisions). They were labelled
with `tools/labelling/label_additions.py`:

1. **Packets** with only the added profiles, same format and rubric as the first pass; the
   batch file records them as `added_later`.
2. **One fresh blind labeller** for all five small packets (1–4 profiles each), with the same
   restrictions as the first pass: it saw only the rubric and the packets.
3. **Same mechanical checks.** Existing labels were refused if touched, and the 150 first-pass
   labels and their splits are unchanged (a test checks this).
4. **Split on their own,** one third of each grade to the holdout: 3 of the 10.

The labels agree with the designed outcome on all 10. Judgement calls the labeller flagged:
Linux shown only through kernel, systemd and iptables work counted as Linux; Ruby tools and
awk one-liners counted as scripting; "wrote CUDA kernels for its attention layers" counted as
CUDA kernel optimization; one-line Kafka use ("sent stock-change messages to Kafka") counted
as Kafka.

## Decisions made during review

**B2 scripted answers changed once, before any system work.** The first B2 run had Python
as a must-have tool. The B2 profiles show Python only in their skills lists, and the rubric
correctly treats skills-list-only claims as unknown. As a result, no B2 profile could qualify,
and an answer key with no fits cannot measure recall. The scripted answer was changed to "no
specific tool is required", and B2 was relabelled by a new blind labeller. The labels were not
edited by hand.

**Three disagreements with the design, all kept as labelled.** All three are B4 profiles, and
each label is correct under the rubric's strict reading of the brief:

| Profile | Designed as | Labelled | Why the label stands |
|---|---|---|---|
| P0096 | Relaxed fit (C++, arXiv preprints) | 0 | C++ is adjacent to Rust (`not_met`), as the brief is written |
| P0197 | Relaxed fit (Triton, talks) | 0 | Triton is not CUDA; talks are not published research |
| P0140 | Provisional | 0 | "Familiar with Rust" is weak wording, so `not_met` under the rubric |

These profiles were written to fit only in the **relaxed** B4 scenario. The strict answer key
correctly excludes them; the scenario comparison is where they are expected to appear.

**Judgement calls the labellers flagged** (kept as labelled, listed for transparency):
- **B2, P0015:** LLM inference-serving infrastructure counted as "LLM-powered features in
  production" (grade 3). A stricter reading would make it `not_met`.
- **B1, P0041:** Spring Boot work counted as Java.
- **B3, P0160:** a team that grew from 2 to 6 counted as 2+ years managing 5+.
- **B5, P0110 and P0193:** thin Linux evidence gave grade 2, not 3.

## Limitations

- **Single labeller per brief, and an AI one.** Labels are not independent human judgements;
  there is no inter-annotator agreement score. Mitigations: a written rubric, blindness to
  the manifest, mechanical checks, the comparison with designed outcomes, and a 20-label
  human spot-check (`MANIFEST_AGREEMENT.md`): all 20 agreed with, three of them noted as
  judgement calls that don't change the grade.
- **Same model family as the system's LLM.** Errors could be correlated with the agent's
  parsing. The evidence scorer that decides verdicts is not an LLM, which limits this risk.
- **The rubric author also wrote the profiles.** Leakage is controlled by keeping the labeller
  blind, but the rubric's examples come from the same mind that designed the traps.
- **In production,** labels would come from two or more trained annotators with measured
  agreement, plus implicit labels from recruiter actions (shortlist, reject with a reason,
  hire).
