"""The three operations on candidate data: search, read, and save an approved shortlist.

Plain Python with no MCP inside, so the rules are easy to test; the MCP server exposes
these methods as tools. Every way into the data goes through here, which is why the
approval check in ``save_shortlist`` can't be bypassed.
"""

from __future__ import annotations

from collections.abc import Iterable
from enum import StrEnum

from hiresense.models import ShortlistSubmission
from hiresense.profile_normalization import CityNormalizer, DataQualityIssue, NormalizedProfile
from hiresense.profile_tools.profile_catalog import ProfileCatalog
from hiresense.profile_tools.tool_results import (
    MAX_TOP_K,
    FlaggedLine,
    ProfileDocument,
    ProfileSummary,
    QualityNote,
    SaveReceipt,
    SearchFilters,
    SearchResult,
)
from hiresense.retrieval import (
    EvidenceUnit,
    SearchHit,
    SearchMode,
    SearchQuery,
    SearchTokenizer,
    UnitSource,
    evidence_units,
)
from hiresense.safety import InjectionDetector
from hiresense.storage import ApprovalRefusedError, ShortlistRepository

# Sources a snippet may come from. A skills-list entry or a bare city isn't evidence of
# anything, so it would make a misleading snippet.
_SNIPPET_SOURCES = frozenset(
    {UnitSource.TITLE, UnitSource.SUMMARY, UnitSource.JOB_TITLE, UnitSource.JOB_DESCRIPTION}
)

_DESCRIPTIVE_SOURCES = frozenset({UnitSource.SUMMARY, UnitSource.JOB_DESCRIPTION})


class ToolErrorKind(StrEnum):
    """Why a tool call was turned down. None of these is fixed by trying again."""

    INVALID_INPUT = "invalid_input"
    NOT_FOUND = "not_found"
    REFUSED = "refused"


class ProfileToolError(Exception):
    def __init__(self, kind: ToolErrorKind, message: str) -> None:
        super().__init__(message)
        self.kind = kind


class ProfileTools:
    def __init__(
        self,
        catalog: ProfileCatalog,
        shortlists: ShortlistRepository,
        cities: CityNormalizer,
        tokenizer: SearchTokenizer,
        injection_detector: InjectionDetector,
    ) -> None:
        self._catalog = catalog
        self._shortlists = shortlists
        self._cities = cities
        self._tokenizer = tokenizer
        self._injections = injection_detector

    # --- search_profiles ---

    def search_profiles(
        self,
        query: str,
        *,
        mode: SearchMode = SearchMode.HYBRID,
        top_k: int = 20,
        exclude_ids: Iterable[str] = (),
        filters: SearchFilters | None = None,
        expand_terms: bool = False,
    ) -> SearchResult:
        search_query = SearchQuery.from_text(query)
        if not search_query.parts:
            raise ProfileToolError(ToolErrorKind.INVALID_INPUT, "the query is empty")
        if not 1 <= top_k <= MAX_TOP_K:
            raise ProfileToolError(
                ToolErrorKind.INVALID_INPUT, f"top_k must be between 1 and {MAX_TOP_K}"
            )
        filters = filters or SearchFilters()
        wanted_cities = self._wanted_cities(filters)
        excluded = set(exclude_ids)

        # Rank everything, then screen. At this size that costs milliseconds; at scale the
        # filters would run inside the search engine instead (see docs/DECISIONS.md).
        ranked = self._catalog.search_index.search(
            search_query, len(self._catalog), mode, expand_terms=expand_terms
        )
        hits: list[ProfileSummary] = []
        screened_out = 0
        for hit in ranked:
            if hit.profile_id in excluded:
                continue
            profile = self._catalog.get(hit.profile_id)
            if profile is None:
                continue
            passes, notes = _screen(profile, filters, wanted_cities)
            if not passes:
                screened_out += 1
                continue
            if len(hits) < top_k:
                hits.append(self._summary(profile, hit, search_query, notes))
        found = {hit.id for hit in hits}
        thin = tuple(
            pid
            for pid in self._catalog.search_index.sparse_profile_ids
            if pid not in excluded
            and pid not in found
            and (profile := self._catalog.get(pid)) is not None
            and _screen(profile, filters, wanted_cities)[0]
        )
        return SearchResult(
            query=query,
            mode=mode,
            hits=tuple(hits),
            screened_out=screened_out,
            thin_profile_ids=thin,
        )

    def _wanted_cities(self, filters: SearchFilters) -> frozenset[str]:
        wanted: set[str] = set()
        for name in filters.cities:
            location = self._cities.normalize(name)
            if location.city is None or not location.is_recognised:
                raise ProfileToolError(
                    ToolErrorKind.INVALID_INPUT, f"city {name!r} is not in the city list"
                )
            wanted.add(location.city)
        return frozenset(wanted)

    def _summary(
        self,
        profile: NormalizedProfile,
        hit: SearchHit,
        query: SearchQuery,
        notes: tuple[str, ...],
    ) -> ProfileSummary:
        snippet = self._snippet(profile, hit, query)
        return ProfileSummary(
            id=profile.id,
            title=profile.profile.title,
            city=profile.location.city,
            city_recognised=profile.location.is_recognised,
            is_remote=profile.location.is_remote,
            years_experience=profile.profile.years_experience,
            snippet=snippet.text if snippet else None,
            snippet_field=snippet.source_field if snippet else None,
            score=hit.score,
            screening_notes=notes,
        )

    def _snippet(
        self, profile: NormalizedProfile, hit: SearchHit, query: SearchQuery
    ) -> EvidenceUnit | None:
        """The closest-matching sentence, preferring descriptions over bare titles; failing
        that, the first sentence that shares a word with the query."""
        matched = [m.unit for m in hit.matched_units if self._may_be_snippet(m.unit)]
        query_terms = set(self._tokenizer.tokenize(query.text))
        candidates = [u for u in evidence_units(profile.profile) if self._may_be_snippet(u)]
        sharing = [u for u in candidates if query_terms & set(self._tokenizer.tokenize(u.text))]
        for pool in (matched, sharing):
            for unit in pool:
                if unit.source in _DESCRIPTIVE_SOURCES:
                    return unit
            if pool:
                return pool[0]
        return candidates[0] if candidates else None

    def _may_be_snippet(self, unit: EvidenceUnit) -> bool:
        return unit.source in _SNIPPET_SOURCES and not self._injections.is_injection(unit.text)

    # --- read_profile ---

    def read_profile(self, profile_id: str) -> ProfileDocument:
        profile = self._catalog.get(profile_id)
        if profile is None:
            raise ProfileToolError(ToolErrorKind.NOT_FOUND, f"no profile with id {profile_id!r}")
        flagged = tuple(
            FlaggedLine(source_field=unit.source_field, text=unit.text)
            for unit in evidence_units(profile.profile)
            if unit.source is not UnitSource.CITY and self._injections.is_injection(unit.text)
        )
        return ProfileDocument(
            profile=profile.profile,
            city=profile.location.city,
            city_recognised=profile.location.is_recognised,
            is_remote=profile.location.is_remote,
            history_years=profile.history_years,
            quality_notes=tuple(
                QualityNote(
                    issue=flag.issue.value, source_field=flag.source_field, detail=flag.detail
                )
                for flag in profile.quality_flags
            ),
            flagged_lines=flagged,
        )

    # --- save_shortlist ---

    def save_shortlist(
        self, run_id: str, approval_token: str, shortlist: ShortlistSubmission
    ) -> SaveReceipt:
        """Save only with a recruiter's token, issued for exactly this shortlist."""
        unknown = [pid for pid in shortlist.profile_ids if pid not in self._catalog]
        if unknown:
            raise ProfileToolError(
                ToolErrorKind.REFUSED, f"the shortlist names unknown profiles: {unknown}"
            )
        try:
            saved = self._shortlists.save_approved(run_id, approval_token, shortlist)
        except ApprovalRefusedError as refusal:
            raise ProfileToolError(ToolErrorKind.REFUSED, str(refusal)) from refusal
        return SaveReceipt(
            shortlist_id=saved.shortlist_id,
            run_id=run_id,
            member_ids=tuple(m.profile_id for m in shortlist.members),
            provisional_ids=tuple(m.profile_id for m in shortlist.provisional),
        )


def _screen(
    profile: NormalizedProfile, filters: SearchFilters, wanted_cities: frozenset[str]
) -> tuple[bool, tuple[str, ...]]:
    """Whether the candidate passes the filters, and what couldn't be checked."""
    notes: list[str] = []
    if wanted_cities:
        location = profile.location
        if location.is_remote and filters.include_remote:
            pass
        elif location.city is None:
            notes.append(
                "works remotely, no city given; location not checked"
                if location.is_remote
                else "no city given; location not checked"
            )
        elif not location.is_recognised:
            notes.append(f"city {location.city!r} not recognised; location not checked")
        elif location.city not in wanted_cities:
            return False, ()
    if filters.min_years is not None or filters.max_years is not None:
        stated = profile.profile.years_experience
        years = stated if stated is not None else profile.history_years
        if years is None:
            notes.append("years of experience unknown; not checked")
        elif profile.has_issue(DataQualityIssue.YEARS_CLAIM_MISMATCH):
            notes.append("stated years contradict the job dates; not checked")
        elif (filters.min_years is not None and years < filters.min_years) or (
            filters.max_years is not None and years > filters.max_years
        ):
            return False, ()
    return True, tuple(notes)
