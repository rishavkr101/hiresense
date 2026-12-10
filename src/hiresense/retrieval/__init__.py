"""Finding candidate profiles for a query: BM25 keyword search + embedding search, fused.

This is the retrieval step of the system's RAG design. It ranks; it never decides who
qualifies (that is the evidence scorer's job) and never filters on city or years.
"""

from hiresense.retrieval.evidence_units import (
    EvidenceUnit,
    UnitSource,
    evidence_units,
    split_sentences,
)
from hiresense.retrieval.hybrid_search import (
    MatchedUnit,
    ProfileSearchIndex,
    SearchHit,
    SearchMode,
    SearchQuery,
)
from hiresense.retrieval.keyword_index import KeywordIndex, ScoredProfile
from hiresense.retrieval.query_expansion import QueryExpander
from hiresense.retrieval.skill_vocabulary import RequirementTerms, SkillVocabulary
from hiresense.retrieval.text_embedder import (
    HASHING_EMBEDDER,
    FastEmbedEmbedder,
    HashingEmbedder,
    TextEmbedder,
    create_embedder,
)
from hiresense.retrieval.text_tokenizer import SearchTokenizer
from hiresense.retrieval.vector_index import (
    FlatVectorIndex,
    HnswVectorIndex,
    VectorIndex,
    create_vector_index,
)

__all__ = [
    "HASHING_EMBEDDER",
    "EvidenceUnit",
    "FastEmbedEmbedder",
    "FlatVectorIndex",
    "HashingEmbedder",
    "HnswVectorIndex",
    "KeywordIndex",
    "MatchedUnit",
    "ProfileSearchIndex",
    "QueryExpander",
    "RequirementTerms",
    "ScoredProfile",
    "SearchHit",
    "SearchMode",
    "SearchQuery",
    "SearchTokenizer",
    "SkillVocabulary",
    "TextEmbedder",
    "UnitSource",
    "VectorIndex",
    "create_embedder",
    "create_vector_index",
    "evidence_units",
    "split_sentences",
]
