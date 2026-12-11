# B1: Recruiter feedback re-ranks the draft, then the shortlist is approved

## The brief

> Senior backend engineer in Bengaluru, 5-8 years experience, strong Java and Kafka, experience building scalable distributed systems. Product company background preferred.

## What happened

1. The draft is ready; the run waits for the recruiter's approval.
2. **Draft before feedback:**
   
   - Shortlist: P0061, P0027, P0031, P0152, P0041
   - Provisional: P0065, P0059, P0077, P0063, P0082, P0001, P0007, P0232
3. The recruiter gives feedback: *"Drop P0061, their Kafka work looks too shallow for this role. Prefer people from product companies."*
4. The draft is ready; the run waits for the recruiter's approval.
5. Read by the llm as: drop P0061; prefer P1.
6. **Final draft, as approved:**
   
   - Shortlist: P0027, P0031, P0152, P0041, P0246
   - Provisional: P0065, P0059, P0077, P0063, P0082, P0001, P0007, P0232
7. The recruiter approves. Saved through the MCP server as shortlist `03037dde-24dc-4d4f-bbdf-00190ad5d155` (status `saved`).

## Requirements

| Id | Kind | Category | Requirement |
|---|---|---|---|
| M1 | must | location | Bengaluru |
| M2 | must | years | 5-8 years experience |
| M3 | must | skill | Java |
| M4 | must | skill | Kafka |
| M5 | must | skill | Scalable distributed systems |
| P1 | preference | industry | Product company background |
| I1 | inferred | title | Senior level |

## Final shortlist

**1. P0027**, Lead Engineer, Bengaluru (flags: stale)

- Bengaluru: "Bengaluru" (`city`, rules)
- 5-8 years experience: "8" (`years_experience`, rules)
- Java: "Architected the shipment-tracking platform: Java services consuming Apache Kafka topics across 120 partitions, scaled for 5x peak-season traffic." (`jobs[0].description`, rules)
- Kafka: "Architected the shipment-tracking platform: Java services consuming Apache Kafka topics across 120 partitions, scaled for 5x peak-season traffic." (`jobs[0].description`, rules)
- Scalable distributed systems: "Built a distributed inventory reservation service in Java using Kafka and Redis." (`jobs[1].description`, rules)

*Met Bengaluru "Bengaluru", experience "8" years, Java and Kafka experience, and scalable systems, but flagged as stale.*

**2. P0031**, Engineer II, Bengaluru

- Bengaluru: "Bengaluru" (`city`, rules)
- 5-8 years experience: "5" (`years_experience`, rules)
- Java: "Wrote high-throughput event consumers in Java 17 for a pub-sub log built on Apache Kafka, scaling matchmaking across a distributed fleet." (`jobs[0].description`, rules)
- Kafka: "Wrote high-throughput event consumers in Java 17 for a pub-sub log built on Apache Kafka, scaling matchmaking across a distributed fleet." (`jobs[0].description`, rules)
- Scalable distributed systems: "Wrote high-throughput event consumers in Java 17 for a pub-sub log built on Apache Kafka, scaling matchmaking across a distributed fleet." (`jobs[0].description`, rules)

*Met all must‑haves: Bengaluru "Bengaluru", experience "5" years, Java, Kafka, and scalable distributed systems.*

**3. P0152**, Senior Backend Engineer, Bengaluru

- Bengaluru: "Bangalore" (`city`, rules)
- 5-8 years experience: "6" (`years_experience`, rules)
- Java: "Designed an event-driven settlement system on Kafka Streams and Java 17, handling 40k transactions per second with exactly-once processing across a distributed cluster." (`jobs[0].description`, rules)
- Kafka: "Designed an event-driven settlement system on Kafka Streams and Java 17, handling 40k transactions per second with exactly-once processing across a distributed cluster." (`jobs[0].description`, rules)
- Scalable distributed systems: "Designed an event-driven settlement system on Kafka Streams and Java 17, handling 40k transactions per second with exactly-once processing across a distributed cluster." (`jobs[0].description`, rules)

*Met all must‑haves: Bengaluru "Bangalore", experience "6" years, Java, Kafka, and scalable distributed systems.*

**4. P0041**, Senior Software Engineer, Bengaluru

- Bengaluru: "Bengaluru" (`city`, rules)
- 5-8 years experience: "7" (`years_experience`, rules)
- Java: "Led the migration of payment services to Spring Boot microservices deployed across three availability zones." (`jobs[0].description`, rules)
- Kafka: "Built Kafka pipelines processing 1M events/day for order tracking." (`jobs[0].description`, rules)
- Scalable distributed systems: "Led the migration of payment services to Spring Boot microservices deployed across three availability zones." (`jobs[0].description`, rules)

*Met all must‑haves: Bengaluru "Bengaluru", experience "7" years, Java, Kafka, and scalable distributed systems.*

**5. P0246**, Senior Software Engineer, Bengaluru

- Bengaluru: "Bengaluru, Karnataka" (`city`, rules)
- 5-8 years experience: "6" (`years_experience`, rules)
- Java: "Built Java ingestion services publishing viewing events to Kafka and scaled the pipeline to 3 billion events per day on a distributed cluster." (`jobs[0].description`, rules)
- Kafka: "Built Java ingestion services publishing viewing events to Kafka and scaled the pipeline to 3 billion events per day on a distributed cluster." (`jobs[0].description`, rules)
- Scalable distributed systems: "Built Java ingestion services publishing viewing events to Kafka and scaled the pipeline to 3 billion events per day on a distributed cluster." (`jobs[0].description`, rules)

*Met all must‑haves: Bengaluru "Bengaluru", experience "6" years, Java, Kafka, and scalable distributed systems.*

## Provisional (nothing failed; something unconfirmed)

| Profile | Title | Unconfirmed |
|---|---|---|
| P0065 | Senior Software Engineer | Kafka |
| P0059 | Senior Software Engineer | 5-8 years experience |
| P0077 | Senior Software Engineer | Bengaluru |
| P0063 | Solutions Consultant | Scalable distributed systems |
| P0082 | Member of Technical Staff | Scalable distributed systems |
| P0001 | - | Bengaluru, 5-8 years experience, Java, Kafka, Scalable distributed systems |
| P0007 | - | Bengaluru, 5-8 years experience, Java, Kafka, Scalable distributed systems |
| P0232 | - | Bengaluru, 5-8 years experience, Java, Kafka, Scalable distributed systems |

Assessed 18, excluded 5 (adjacent_skill: 1, not_found: 2, recruiter_feedback: 1, weak_wording: 2). Stopped: 6 candidates meet every must-have

## Cost

36 trace steps, 0 LLM calls, 7,340 tokens in, 5,199 out, $0.0061.

The full shortlist with every evidence quote and rationale is in `results.json`; every step, with its inputs, outputs, decision, tokens, cost and timing, is in `trace.jsonl`.
