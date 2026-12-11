"""The composition root: the one place that builds the system's objects and wires them.

Every other module receives what it needs through its constructor and never reads settings
or files itself. Tests build their own objects (often with fakes) instead of using this.
Components are created on first use and then reused, so building the container is cheap.
"""

from __future__ import annotations

import logging
import sys
from datetime import timedelta
from functools import cached_property
from pathlib import Path

from mcp import StdioServerParameters

from hiresense.brief_parsing import BriefParseTask, RuleBasedBriefParser
from hiresense.clock import Clock, SystemClock
from hiresense.data_loading import ProfileLoader
from hiresense.evidence_scoring import (
    EvidenceLexicon,
    EvidenceMatcher,
    EvidenceScorer,
    KeywordBaseline,
    LocationCheck,
    YearsCheck,
)
from hiresense.llm import (
    AnthropicClient,
    ChatModelClient,
    JsonMode,
    LLMGateway,
    OpenAICompatibleClient,
    PriceTable,
    RecordedResponses,
)
from hiresense.models import RunLimits
from hiresense.profile_normalization import CityNormalizer, DataQualityChecker, ProfileNormalizer
from hiresense.profile_tools import ProfileCatalog, ProfileTools
from hiresense.ranking import EvidenceReranker, RelevanceModel, create_relevance_model
from hiresense.retrieval import (
    ProfileSearchIndex,
    QueryExpander,
    SearchTokenizer,
    SkillVocabulary,
    TextEmbedder,
    create_embedder,
)
from hiresense.safety import InjectionDetector
from hiresense.second_opinion import SecondOpinionTask
from hiresense.settings import LLMMode, LLMProvider, Settings
from hiresense.shortlist_agent import (
    AgentSkills,
    AgentStores,
    FeedbackTask,
    PlannerTask,
    RationaleTask,
    RuleBasedPlanner,
    SearchStrategies,
    ShortlistAgent,
    ShortlistBuilder,
    StoppingRules,
)
from hiresense.storage import (
    ApprovalRepository,
    AssessmentRepository,
    Database,
    FeedbackRepository,
    IdempotencyRepository,
    RequirementRepository,
    RunRepository,
    ShortlistRepository,
    TraceStepRepository,
)
from hiresense.tracing import TracePayloadCleaner, TraceRecorder

logger = logging.getLogger(__name__)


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

    @cached_property
    def profile_catalog(self) -> ProfileCatalog:
        """Every profile, loaded, normalised and indexed for search."""
        path = self.settings.data_dir / "profiles.json"
        loaded = ProfileLoader().load_file(path)
        if loaded.issues:
            logger.info("%s: %d load issues (fields ignored or dropped)", path, len(loaded.issues))
        profiles = [self.profile_normalizer.normalize(profile) for profile in loaded.profiles]
        index = ProfileSearchIndex(
            self.tokenizer, self.embedder, self.settings.vector_index, self.query_expander
        )
        return ProfileCatalog(profiles, index)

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
    def approval_repository(self) -> ApprovalRepository:
        lifetime = timedelta(hours=self.settings.approval_token_hours)
        return ApprovalRepository(self.database, self.clock, lifetime)

    @cached_property
    def shortlist_repository(self) -> ShortlistRepository:
        return ShortlistRepository(self.database, self.approval_repository, self.clock)

    @cached_property
    def feedback_repository(self) -> FeedbackRepository:
        return FeedbackRepository(self.database, self.clock)

    @cached_property
    def idempotency_repository(self) -> IdempotencyRepository:
        return IdempotencyRepository(self.database, self.clock)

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

    # --- LLM ---

    @cached_property
    def price_table(self) -> PriceTable:
        return PriceTable.from_yaml_file(self.settings.config_dir / "prices.yaml")

    @cached_property
    def recorded_responses(self) -> RecordedResponses:
        return RecordedResponses(self.settings.llm_cache_dir)

    @cached_property
    def chat_model_client(self) -> ChatModelClient | None:
        """The provider adapter; only live mode talks to a provider."""
        settings = self.settings
        if settings.llm_mode is not LLMMode.LIVE or settings.llm_api_key is None:
            return None
        api_key = settings.llm_api_key.get_secret_value()
        if settings.llm_provider is LLMProvider.ANTHROPIC:
            return AnthropicClient(
                api_key,
                settings.llm_model,
                timeout_seconds=settings.llm_timeout_seconds,
                network_retries=settings.llm_network_retries,
                effort=settings.llm_effort,
            )
        assert settings.llm_base_url is not None  # checked by Settings
        return OpenAICompatibleClient(
            api_key,
            settings.llm_model,
            settings.llm_base_url,
            timeout_seconds=settings.llm_timeout_seconds,
            network_retries=settings.llm_network_retries,
            json_mode=JsonMode(settings.llm_json_mode),
            provider_order=tuple(
                name.strip() for name in settings.llm_provider_order.split(",") if name.strip()
            ),
        )

    @cached_property
    def llm_gateway(self) -> LLMGateway:
        return LLMGateway(
            self.settings.llm_mode,
            self.chat_model_client,
            self.recorded_responses,
            self.price_table,
            self.run_repository,
            self.trace_recorder,
            provider=self.settings.llm_provider.value,
            model=self.settings.llm_model,
            reuse_recordings=self.settings.llm_reuse_recordings,
        )

    @cached_property
    def brief_parse_task(self) -> BriefParseTask:
        groups = self.skill_vocabulary.synonym_groups
        return BriefParseTask(RuleBasedBriefParser(self.city_normalizer, groups))

    @cached_property
    def second_opinion_task(self) -> SecondOpinionTask:
        return SecondOpinionTask(self.injection_detector)

    # --- profile tools (MCP) ---

    @cached_property
    def profile_tools(self) -> ProfileTools:
        return ProfileTools(
            self.profile_catalog,
            self.shortlist_repository,
            self.city_normalizer,
            self.tokenizer,
            self.injection_detector,
        )

    @cached_property
    def mcp_server_parameters(self) -> StdioServerParameters:
        """How the agent starts the profile server: a separate process, over stdio.

        The server gets this process's data, storage and model settings explicitly, so both
        sides use the same database. It never calls the LLM, so it runs in mock mode and
        needs no API key.
        """
        settings = self.settings
        return StdioServerParameters(
            command=sys.executable,
            args=["-m", "hiresense.mcp_server"],
            cwd=str(Path.cwd()),
            env={
                "LLM_MODE": "mock",
                "DATABASE_PATH": str(settings.database_path.resolve()),
                "DATA_DIR": str(settings.data_dir.resolve()),
                "CONFIG_DIR": str(settings.config_dir.resolve()),
                "MODEL_CACHE_DIR": str(settings.model_cache_dir.resolve()),
                "EMBEDDING_MODEL": settings.embedding_model,
                "VECTOR_INDEX": settings.vector_index.value,
                "AS_OF_DATE": str(settings.as_of_date),
                "APPROVAL_TOKEN_HOURS": str(settings.approval_token_hours),
            },
        )

    # --- the agent ---

    @cached_property
    def stopping_rules(self) -> StoppingRules:
        return StoppingRules(max_rounds=self.settings.max_rounds)

    @cached_property
    def shortlist_agent(self) -> ShortlistAgent:
        stores = AgentStores(
            runs=self.run_repository,
            requirements=self.requirement_repository,
            assessments=self.assessment_repository,
            feedback=self.feedback_repository,
            recorder=self.trace_recorder,
        )
        skills = AgentSkills(
            gateway=self.llm_gateway,
            brief_parser=self.brief_parse_task,
            second_opinion=self.second_opinion_task,
            planner_task=PlannerTask(),
            rationale_task=RationaleTask(),
            feedback_task=FeedbackTask(),
            normalizer=self.profile_normalizer,
            scorer=self.evidence_scorer,
            reranker=self.evidence_reranker,
            strategies=SearchStrategies(self.city_normalizer, self.skill_vocabulary),
            planner=RuleBasedPlanner(self.stopping_rules),
            stopping=self.stopping_rules,
            builder=ShortlistBuilder(self.evidence_reranker),
        )
        return ShortlistAgent(
            stores,
            skills,
            limits=self.run_limits,
            max_second_opinions=self.settings.max_second_opinions,
            parallel_llm_calls=self.settings.parallel_llm_calls,
        )
