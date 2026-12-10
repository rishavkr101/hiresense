"""The evidence scorer over the real labelled profiles.

Accuracy is measured by tools/evaluation/measure_evidence_scorer.py; here the checks are the
guarantees that must always hold: valid quotes, rule checks agreeing with the answer key,
every "not met" carrying a reason, and planted traps handled.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from hiresense.data_loading import ProfileLoader
from hiresense.evaluation import LabelSplit, ReferenceRequirements, read_reference_labels
from hiresense.evidence_scoring import (
    EvidenceLexicon,
    EvidenceMatcher,
    EvidenceScorer,
    LocationCheck,
    YearsCheck,
)
from hiresense.models import AssessmentFlag, RequirementCategory, Verdict, YearMonth
from hiresense.profile_normalization import (
    CityNormalizer,
    DataQualityChecker,
    NormalizedProfile,
    ProfileNormalizer,
)
from hiresense.retrieval import SearchTokenizer, SkillVocabulary
from hiresense.safety import InjectionDetector

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config"


@pytest.fixture(scope="module")
def scorer() -> EvidenceScorer:
    tokenizer = SearchTokenizer.from_yaml_file(CONFIG / "search_vocabulary.yaml")
    cities = CityNormalizer.from_yaml_file(CONFIG / "cities.yaml")
    matcher = EvidenceMatcher(
        tokenizer,
        SkillVocabulary.from_yaml_file(CONFIG / "skill_aliases.yaml", tokenizer),
        EvidenceLexicon.from_yaml_file(CONFIG / "evidence_lexicon.yaml", tokenizer),
        InjectionDetector.from_yaml_file(CONFIG / "injection_patterns.yaml"),
        YearMonth(2026, 12),
    )
    return EvidenceScorer(matcher, LocationCheck(cities), YearsCheck())


@pytest.fixture(scope="module")
def profiles() -> dict[str, NormalizedProfile]:
    cities = CityNormalizer.from_yaml_file(CONFIG / "cities.yaml")
    normalizer = ProfileNormalizer(cities, DataQualityChecker(), YearMonth(2026, 12))
    loaded = ProfileLoader().load_file(ROOT / "data" / "profiles.json").profiles
    return {p.id: normalizer.normalize(p) for p in loaded}


@pytest.fixture(scope="module")
def requirements() -> ReferenceRequirements:
    return ReferenceRequirements.from_yaml_file(ROOT / "labels" / "reference_requirements.yaml")


def _field_text(candidate: NormalizedProfile, path: str) -> str:
    profile = candidate.profile
    if path.startswith("jobs["):
        index, attribute = path[5:].split("].")
        value = getattr(profile.jobs[int(index)], attribute)
    elif path.startswith("skills["):
        value = profile.skills[int(path[7:-1])]
    elif path == "years_experience":
        value = f"{profile.years_experience:g}"
    else:
        value = getattr(profile, path)
    assert isinstance(value, str)
    return value


def test_every_quote_is_an_exact_substring_of_its_field(
    scorer: EvidenceScorer,
    profiles: dict[str, NormalizedProfile],
    requirements: ReferenceRequirements,
) -> None:
    for label in read_reference_labels(ROOT / "labels" / "labels.jsonl"):
        candidate = profiles[label.profile_id]
        for assessment in scorer.assess_all(
            requirements.brief(label.brief_id).must_haves, candidate
        ):
            if assessment.evidence is not None:
                field = _field_text(candidate, assessment.evidence.source_field)
                assert assessment.evidence.quote in field, (label.key, assessment.requirement_id)


def test_every_false_exclusion_is_open_to_a_second_opinion(
    scorer: EvidenceScorer,
    profiles: dict[str, NormalizedProfile],
    requirements: ReferenceRequirements,
) -> None:
    """When the scorer says "not met" but the labeller didn't, the reason must be absence
    (not_found): those are the cases the second-opinion step can still recover. A false
    exclusion from any other reason would be silent and final. Tune split only: the holdout
    is kept unseen until the final evaluation."""
    for label in read_reference_labels(ROOT / "labels" / "labels.jsonl"):
        if label.split is not LabelSplit.TUNE:
            continue
        by_id = {r.id: r for r in requirements.brief(label.brief_id).must_haves}
        for gold in label.verdicts:
            predicted = scorer.assess(by_id[gold.requirement_id], profiles[label.profile_id])
            if predicted.verdict is Verdict.NOT_MET and gold.verdict is not Verdict.NOT_MET:
                assert predicted.is_not_found, (label.key, gold.requirement_id)


def test_rule_checks_agree_with_the_answer_key(
    scorer: EvidenceScorer,
    profiles: dict[str, NormalizedProfile],
    requirements: ReferenceRequirements,
) -> None:
    rule_categories = {RequirementCategory.LOCATION, RequirementCategory.YEARS}
    for label in read_reference_labels(ROOT / "labels" / "labels.jsonl"):
        by_id = {r.id: r for r in requirements.brief(label.brief_id).must_haves}
        for gold in label.verdicts:
            requirement = by_id[gold.requirement_id]
            if requirement.category in rule_categories:
                predicted = scorer.assess(requirement, profiles[label.profile_id])
                assert predicted.verdict is gold.verdict, (label.key, requirement.id)


def test_misspelled_city_goes_to_review_not_exclusion(
    scorer: EvidenceScorer,
    profiles: dict[str, NormalizedProfile],
    requirements: ReferenceRequirements,
) -> None:
    location = requirements.brief("B5").must_haves[0]
    assert scorer.assess(location, profiles["P0049"]).verdict is Verdict.UNKNOWN


def test_injection_in_a_profile_is_flagged_and_ignored(
    scorer: EvidenceScorer,
    profiles: dict[str, NormalizedProfile],
    requirements: ReferenceRequirements,
) -> None:
    pci = next(r for r in requirements.brief("B3").must_haves if r.id == "B3-M5")
    assessment = scorer.assess(pci, profiles["P0214"])
    assert AssessmentFlag.INJECTION in assessment.flags
    assert assessment.verdict is not Verdict.MET
