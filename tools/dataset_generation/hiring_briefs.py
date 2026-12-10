"""The five hiring briefs, one per type the assignment asks for.

``type`` is documentation only: the agent must never read it, since unseen briefs won't have it.
"""

from __future__ import annotations

from typing import Any

HIRING_BRIEFS: tuple[dict[str, Any], ...] = (
    {
        "id": "B1",
        "type": "clear",
        "text": (
            "Senior backend engineer in Bengaluru, 5-8 years experience, strong Java and Kafka, "
            "experience building scalable distributed systems. Product company background "
            "preferred."
        ),
    },
    {
        "id": "B2",
        "type": "vague",
        "text": (
            "We need a rockstar data person who can help us figure out our AI stuff. "
            "Should be smart and move fast."
        ),
    },
    {
        "id": "B3",
        "type": "complex",
        "text": (
            "Engineering manager for payments platform, Pune or remote India. Must have 8+ years "
            "total with at least 2 years managing a team of 5+. Must know Go or Java and PCI-DSS "
            "compliance. Nice to have: fintech background, experience with Kubernetes. Should "
            "have hired engineers before."
        ),
    },
    {
        "id": "B4",
        "type": "hard_to_fill",
        "text": (
            "Staff ML engineer in Hyderabad with 10+ years, production experience in Rust, CUDA "
            "kernel optimization, and LLM inference serving at scale. Must have published "
            "research."
        ),
    },
    {
        "id": "B5",
        "type": "transferable_skills",
        "text": (
            "Site Reliability Engineer, Chennai, 3+ years. Open to candidates from backend, "
            "DevOps, or systems admin backgrounds who have strong Linux, scripting, and "
            "incident-handling experience, even without the SRE title."
        ),
    },
)
