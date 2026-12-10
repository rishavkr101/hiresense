"""Planted profiles added in dataset revision 2: skills shown in different words.

Each profile meets every must-have of its brief plainly, except one, which is shown (or only
seems shown) without the usual words for it. That makes the one paraphrased must-have the
thing being tested:

- **Paraphrase fits**: the person clearly did the work, described without the keyword or
  any synonym the system knows ("carried the pager... wrote up the root cause" for incident
  handling). Keyword matching misses these; only meaning-based evidence can find them.
- **Paraphrase traps**: a sentence on the same topic that is not evidence ("wrote the user
  guide for the outage-alerting dashboard"). Meaning-based evidence must not accept these.

Written in plain recruiter-facing language, without checking how the scorer reads them.

These profiles were added after the first 150 labels were made. They take the ids of
background profiles that were never labelled (``REVISION_2_SLOTS`` in ``build_dataset``), so
every existing id and label stays valid.
"""

from __future__ import annotations

from tools.dataset_generation.planting import MessyCase, PlantedProfile, PlantRole, job, person

PLANTED: tuple[PlantedProfile, ...] = (
    # --- B5: SRE, Chennai, 3+ years, Linux, scripting, incident handling --------------------
    PlantedProfile(
        key="b5-paraphrase-incident",
        brief_id="B5",
        role=PlantRole.HIDDEN_FIT,
        designed_outcome="Incident handling described as carrying the pager and writing up causes.",
        record=person(
            name="Meenakshi Rajendran",
            title="Platform Engineer",
            city="Chennai",
            years=5,
            skills=["Linux", "Bash", "Ansible"],
            jobs=[
                job(
                    "Tollgate Payments",
                    "Platform Engineer",
                    "2021-11",
                    None,
                    "Administer 120 Linux servers for the payments gateway and automate their "
                    "setup with Bash and Ansible. Carried the pager one week in four; when the "
                    "gateway went down at night I restored service, then wrote up the root cause "
                    "and the follow-up fixes for the team.",
                ),
            ],
        ),
    ),
    PlantedProfile(
        key="b5-paraphrase-linux",
        brief_id="B5",
        role=PlantRole.HIDDEN_FIT,
        designed_outcome="Linux shown only through kernel, systemd and iptables work.",
        record=person(
            name="Prakash Venkatesan",
            title="Systems Administrator",
            city="Chennai",
            years=7,
            skills=["Python", "Nagios", "Networking"],
            jobs=[
                job(
                    "Coastline Hosting",
                    "Systems Administrator",
                    "2019-12",
                    None,
                    "Patched kernels, wrote systemd units and maintained iptables rules across 300 "
                    "bare-metal servers. Wrote Python scripts to rotate logs and clean full disks. "
                    "First responder for production incidents and author of the incident reviews.",
                ),
            ],
        ),
    ),
    PlantedProfile(
        key="b5-paraphrase-scripting",
        brief_id="B5",
        role=PlantRole.HIDDEN_FIT,
        designed_outcome="Scripting shown as small Ruby and awk tools, not named as scripting.",
        record=person(
            name="Divya Natarajan",
            title="Site Reliability Engineer",
            city="Chennai",
            years=4,
            skills=["Linux", "Ruby", "Grafana"],
            jobs=[
                job(
                    "Paperkite",
                    "Site Reliability Engineer",
                    "2022-10",
                    None,
                    "Keep the document-signing service on Linux healthy; on-call and incident "
                    "lead for outages. Wrote small Ruby command-line tools and awk one-liners "
                    "that replaced manual restarts and log searches.",
                ),
            ],
        ),
    ),
    PlantedProfile(
        key="b5-paraphrase-trap-incident",
        brief_id="B5",
        role=PlantRole.TRAP,
        designed_outcome="Outage topic without handling outages: documented the alerting tool.",
        messy_cases=(MessyCase.MISLEADING_DESCRIPTION,),
        record=person(
            name="Gokul Subramanian",
            title="Systems Engineer",
            city="Chennai",
            years=5,
            skills=["Linux", "Bash", "Confluence"],
            jobs=[
                job(
                    "Brightwave Telecom",
                    "Systems Engineer",
                    "2021-08",
                    None,
                    "Build and maintain Linux images for the internal build farm, with Bash "
                    "scripts for provisioning. Wrote the user guide for the team's outage-alerting "
                    "dashboard and trained support staff to read it.",
                ),
            ],
        ),
    ),
    # --- B1: backend, Bengaluru, 5-8 years, Java, Kafka, distributed systems ----------------
    PlantedProfile(
        key="b1-paraphrase-distributed",
        brief_id="B1",
        role=PlantRole.HIDDEN_FIT,
        designed_outcome="Distributed systems shown as multi-region, sharded services.",
        record=person(
            name="Ananya Hegde",
            title="Backend Engineer",
            city="Bengaluru",
            years=6,
            skills=["Java", "Kafka", "PostgreSQL"],
            jobs=[
                job(
                    "Quillmart",
                    "Senior Backend Engineer",
                    "2020-12",
                    None,
                    "Built the order service in Java, publishing order events to Kafka. Designed "
                    "it to run across three data centres and keep serving when one region fails; "
                    "split its database across 40 nodes by customer.",
                ),
            ],
        ),
    ),
    PlantedProfile(
        key="b1-paraphrase-trap-distributed",
        brief_id="B1",
        role=PlantRole.TRAP,
        designed_outcome="Java and Kafka on a single-server app; no distributed work shown.",
        messy_cases=(MessyCase.MISLEADING_DESCRIPTION,),
        record=person(
            name="Rohit Kulkarni",
            title="Backend Engineer",
            city="Bengaluru",
            years=6,
            skills=["Java", "Kafka", "MySQL"],
            jobs=[
                job(
                    "Stockroom Labs",
                    "Backend Engineer",
                    "2020-11",
                    None,
                    "Built REST endpoints and admin screens in Java for an inventory app that "
                    "runs on one server for a single warehouse; sent stock-change messages to "
                    "Kafka for the reporting team.",
                ),
            ],
        ),
    ),
    # --- B2 (with the scripted answers): production ML/LLM, Bengaluru, 3+ years -------------
    PlantedProfile(
        key="b2-paraphrase-llm-feature",
        brief_id="B2",
        role=PlantRole.HIDDEN_FIT,
        designed_outcome="LLM feature in production described as a chat-model support assistant.",
        record=person(
            name="Farah Siddiqui",
            title="Software Engineer",
            city="Bengaluru",
            years=5,
            skills=["Python", "FastAPI", "PostgreSQL"],
            jobs=[
                job(
                    "Helpnest",
                    "Software Engineer",
                    "2021-12",
                    None,
                    "Built and shipped a customer-support assistant that answers questions from "
                    "our help-centre articles using a chat model; it now handles 20,000 "
                    "conversations a day in production.",
                ),
            ],
        ),
    ),
    PlantedProfile(
        key="b2-paraphrase-trap-reporting",
        brief_id="B2",
        role=PlantRole.TRAP,
        designed_outcome="Reports on another team's chat assistant; built no model or feature.",
        messy_cases=(MessyCase.MISLEADING_DESCRIPTION,),
        record=person(
            name="Varun Iyer",
            title="Data Analyst",
            city="Bengaluru",
            years=4,
            skills=["SQL", "Python", "Tableau"],
            jobs=[
                job(
                    "Helpnest",
                    "Data Analyst",
                    "2022-06",
                    None,
                    "Built dashboards tracking how customers use the chat assistant another team "
                    "built, and presented weekly reports on its answer quality to leadership.",
                ),
            ],
        ),
    ),
    # --- B3: EM, payments, Pune or remote India, 8+ years, 2+ years managing 5+ -------------
    PlantedProfile(
        key="b3-paraphrase-management",
        brief_id="B3",
        role=PlantRole.HIDDEN_FIT,
        designed_outcome="People management described as heading a group, hiring and reviews.",
        record=person(
            name="Sanjay Deshpande",
            title="Engineering Lead",
            city="Pune",
            years=12,
            skills=["Java", "PCI-DSS", "Spring Boot"],
            jobs=[
                job(
                    "Ledgerline",
                    "Head of Payments Engineering",
                    "2021-04",
                    None,
                    "Head of a payments group of 7 engineers: hired four of them, ran their "
                    "one-to-ones and yearly reviews. Led the card-vault redesign in Java and the "
                    "PCI-DSS audits.",
                ),
                job(
                    "Ledgerline",
                    "Senior Software Engineer",
                    "2014-06",
                    "2021-03",
                    "Built settlement and refund services in Java.",
                ),
            ],
        ),
    ),
    # --- B4: staff ML, Hyderabad, 10+ years, Rust, CUDA, LLM serving, published research ----
    PlantedProfile(
        key="b4-paraphrase-research",
        brief_id="B4",
        role=PlantRole.HIDDEN_FIT,
        designed_outcome="Published research described as a study accepted at an ML conference.",
        record=person(
            name="Lakshmi Prasanna Reddy",
            title="Principal Engineer",
            city="Hyderabad",
            years=12,
            skills=["Rust", "CUDA", "vLLM"],
            jobs=[
                job(
                    "Inferloop",
                    "Principal Engineer",
                    "2019-01",
                    None,
                    "Built the Rust serving layer for our LLM inference platform, handling 50,000 "
                    "requests per second, and wrote CUDA kernels for its attention layers. First "
                    "author of a study on low-bit attention kernels accepted at a major "
                    "machine-learning conference in 2024.",
                ),
                job(
                    "Northgrid Systems",
                    "Senior Engineer",
                    "2014-07",
                    "2018-12",
                    "Wrote C++ and CUDA code for image-processing pipelines.",
                ),
            ],
        ),
    ),
)
