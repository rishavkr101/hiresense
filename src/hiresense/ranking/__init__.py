"""Ordering by meaning: a local cross-encoder scores how well a candidate's work text shows
each must-have. Used after the rules have decided the verdicts, to order each list and to
pick which "not found" cases deserve a second opinion first."""

from hiresense.ranking.evidence_reranker import EvidenceReranker, RankedCandidate
from hiresense.ranking.relevance_model import (
    NO_RERANKER,
    CrossEncoderRelevance,
    RelevanceModel,
    create_relevance_model,
)

__all__ = [
    "NO_RERANKER",
    "CrossEncoderRelevance",
    "EvidenceReranker",
    "RankedCandidate",
    "RelevanceModel",
    "create_relevance_model",
]
