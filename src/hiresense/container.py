"""The composition root: the one place that builds the system's objects and wires them.

Every other module receives what it needs through its constructor and never reads settings
or files itself. Tests build their own objects (often with fakes) instead of using this.
Components are created on first use and then reused, so building the container is cheap.
"""

from __future__ import annotations

from functools import cached_property

from hiresense.clock import Clock, SystemClock
from hiresense.evidence_scoring import (
    EvidenceLexicon,
    EvidenceMatcher,
    EvidenceScorer,
    KeywordBaseline,
    LocationCheck,
    YearsCheck,
)
from hiresense.models import RunLimits
from hiresense.profile_normalization import CityNormalizer, DataQualityChecker, ProfileNormalizer
from hiresense.ranking import EvidenceReranker, RelevanceModel, create_relevance_model
from hiresense.retrieval import (
    QueryExpander,
    SearchTokenizer,
    SkillVocabulary,
    TextEmbedder,
    create_embedder,
)
from hiresense.safety import InjectionDetector
from hiresense.settings import Settings
from hiresense.storage import (
    AssessmentRepository,
    Database,
    RequirementRepository,
    RunRepository,
    TraceStepRepository,
)
from hiresense.tracing import TracePayloadCleaner, TraceRecorder


class Container:
    def __init__(self, settings: Settings, clock: Clock | None = None) -> None:
        self.settings = settings
        self.clock: Clock = clock or SystemClock()

    # --- text and vocabulary ---

    @cached_property
    def tokenizer(self) -> SearchTokenizer:
        return SearchTokenizer.from_yaml_file(self.settings.config_dir / "search_vocabulary.yaml")

    @cached_property
    def skill_vocabulary(self) -> SkillVocabulary:
        path = self.settings.config_dir / "skill_aliases.yaml"
        return SkillVocabulary.from_yaml_file(path, self.tokenizer)

    @cached_property
    def query_expander(self) -> QueryExpander:
        return QueryExpander.from_vocabulary(self.skill_vocabulary, self.tokenizer)

    @cached_property
    def evidence_lexicon(self) -> EvidenceLexicon:
        path = self.settings.config_dir / "evidence_lexicon.yaml"
        return EvidenceLexicon.from_yaml_file(path, self.tokenizer)

    @cached_property
    def injection_detector(self) -> InjectionDetector:
        return InjectionDetector.from_yaml_file(
            self.settings.config_dir / "injection_patterns.yaml"
        )

    @cached_property
    def embedder(self) -> TextEmbedder:
        return create_embedder(
            self.settings.embedding_model, self.settings.model_cache_dir, self.tokenizer
        )

    # --- profiles ---

    @cached_property
    def city_normalizer(self) -> CityNormalizer:
        return CityNormalizer.from_yaml_file(self.settings.config_dir / "cities.yaml")

    @cached_property
    def profile_normalizer(self) -> ProfileNormalizer:
        return ProfileNormalizer(
            self.city_normalizer, DataQualityChecker(), self.settings.as_of_date
        )

    # --- evidence scoring ---

    @cached_property
    def location_check(self) -> LocationCheck:
        return LocationCheck(self.city_normalizer)

    @cached_property
    def years_check(self) -> YearsCheck:
        return YearsCheck()

    @cached_property
    def evidence_matcher(self) -> EvidenceMatcher:
        return EvidenceMatcher(
            self.tokenizer,
            self.skill_vocabulary,
            self.evidence_lexicon,
            self.injection_detector,
            self.settings.as_of_date,
        )

    @cached_property
    def evidence_scorer(self) -> EvidenceScorer:
        return EvidenceScorer(self.evidence_matcher, self.location_check, self.years_check)

    @cached_property
    def keyword_baseline(self) -> KeywordBaseline:
        return KeywordBaseline(self.tokenizer, self.location_check, self.years_check)

    # --- ranking ---

    @cached_property
    def relevance_model(self) -> RelevanceModel | None:
        return create_relevance_model(self.settings.reranker_model, self.settings.model_cache_dir)

    @cached_property
    def evidence_reranker(self) -> EvidenceReranker:
        return EvidenceReranker(self.relevance_model, self.injection_detector)

    # --- storage and trace ---

    @cached_property
    def database(self) -> Database:
        return Database.open(self.settings.database_path)

    @cached_property
    def run_limits(self) -> RunLimits:
        """The budget each new run starts with."""
        return RunLimits(
            max_steps=self.settings.max_steps,
            max_tokens=self.settings.max_tokens_per_run,
            max_cost_usd=self.settings.max_cost_usd_per_run,
        )

    @cached_property
    def run_repository(self) -> RunRepository:
        return RunRepository(self.database, self.clock)

    @cached_property
    def requirement_repository(self) -> RequirementRepository:
        return RequirementRepository(self.database, self.clock)

    @cached_property
    def assessment_repository(self) -> AssessmentRepository:
        return AssessmentRepository(self.database, self.clock)

    @cached_property
    def trace_step_repository(self) -> TraceStepRepository:
        return TraceStepRepository(self.database)

    @cached_property
    def trace_recorder(self) -> TraceRecorder:
        return TraceRecorder(
            self.database,
            self.run_repository,
            self.trace_step_repository,
            TracePayloadCleaner(),
            self.clock,
        )
