"""Seeded generator for background profiles: realistic noise across roles that no brief
targets, so retrieval and ranking have something to cut through.

All vocabulary (names, companies, cities, role templates, noise rates) lives in
``background_vocabulary.yaml``; this module holds only the generation logic.
"""

from __future__ import annotations

import random
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

from hiresense.models import YearMonth
from tools.dataset_generation.planting import JobRecord, ProfileRecord, job, person

VOCABULARY_FILE = Path(__file__).with_name("background_vocabulary.yaml")

_MIN_JOB_MONTHS = 6
_MAX_CAREER_MONTHS = 18 * 12


# --- Shape of the vocabulary file, validated on load ------------------------------------------


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class RoleTemplate(_Frozen):
    titles: tuple[str, str, str]  # junior (<3 years), mid (3-7), senior (8+)
    skills: tuple[str, ...] = Field(min_length=2)
    duties: tuple[str, ...] = Field(min_length=2)

    def title_for(self, years_of_experience: float) -> str:
        if years_of_experience < 3:
            return self.titles[0]
        if years_of_experience < 8:
            return self.titles[1]
        return self.titles[2]


class CityOption(_Frozen):
    name: str
    weight: int = Field(gt=0)
    spellings: tuple[str, ...] = ()


class NoiseRates(_Frozen):
    alternate_city_spelling: float = Field(ge=0, le=1)
    missing_summary: float = Field(ge=0, le=1)
    missing_city: float = Field(ge=0, le=1)
    missing_years: float = Field(ge=0, le=1)


class BackgroundVocabulary(_Frozen):
    first_names: tuple[str, ...]
    last_names: tuple[str, ...]
    product_areas: tuple[str, ...]
    product_companies: tuple[str, ...]
    service_companies: tuple[str, ...]
    product_company_rate: float = Field(ge=0, le=1)
    cities: tuple[CityOption, ...]
    rates: NoiseRates
    roles: tuple[RoleTemplate, ...]

    @classmethod
    def from_yaml_file(cls, path: Path = VOCABULARY_FILE) -> BackgroundVocabulary:
        return cls.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


# --- Generation -------------------------------------------------------------------------------


class BackgroundProfileGenerator:
    """Produces background profiles from a vocabulary. Same seed, same profiles."""

    def __init__(
        self, vocabulary: BackgroundVocabulary, rng: random.Random, as_of: YearMonth
    ) -> None:
        self._vocabulary = vocabulary
        self._rng = rng
        self._as_of = as_of

    def generate(self, count: int) -> list[ProfileRecord]:
        return [self._profile() for _ in range(count)]

    def _profile(self) -> ProfileRecord:
        rng, vocabulary, rates = self._rng, self._vocabulary, self._vocabulary.rates
        role = rng.choice(vocabulary.roles)
        career_months = rng.randint(12, _MAX_CAREER_MONTHS)
        skills = rng.sample(role.skills, k=min(len(role.skills), rng.randint(3, 5)))
        jobs = self._career(role, skills, career_months)
        current_title = jobs[0]["title"]

        return person(
            name=f"{rng.choice(vocabulary.first_names)} {rng.choice(vocabulary.last_names)}",
            title=current_title,
            city=None if rng.random() < rates.missing_city else self._city(),
            years=None if rng.random() < rates.missing_years else round(career_months / 12),
            skills=skills,
            summary=None
            if rng.random() < rates.missing_summary
            else f"{current_title} with experience in {skills[0]} and {skills[1]}.",
            jobs=jobs,
        )

    def _career(self, role: RoleTemplate, skills: list[str], career_months: int) -> list[JobRecord]:
        """Jobs from most recent to oldest, back to back, the most recent still current."""
        job_count = (
            1 if career_months < 30 else self._rng.randint(2, min(4, career_months // 24 + 1))
        )
        duties = self._rng.sample(role.duties, k=len(role.duties))  # shuffled, so jobs differ

        jobs: list[JobRecord] = []
        last_month = self._as_of
        months_before_this_job = career_months
        for position, length in enumerate(self._split(career_months, job_count)):
            first_month = _shift(last_month, -(length - 1))
            months_before_this_job -= length
            jobs.append(
                job(
                    self._company(),
                    role.title_for(years_of_experience=months_before_this_job / 12),
                    str(first_month),
                    None if position == 0 else str(last_month),
                    self._description(duties, position, skills),
                )
            )
            last_month = _shift(first_month, -1)
        return jobs

    def _split(self, total_months: int, parts: int) -> list[int]:
        """Job lengths summing to ``total_months``, each at least ``_MIN_JOB_MONTHS``."""
        if parts == 1:
            return [total_months]
        cut_range = range(_MIN_JOB_MONTHS, total_months - _MIN_JOB_MONTHS + 1)
        cuts = sorted(self._rng.sample(cut_range, parts - 1))
        bounds = [0, *cuts, total_months]
        lengths = [bounds[i + 1] - bounds[i] for i in range(parts)]
        if min(lengths) >= _MIN_JOB_MONTHS:
            return lengths
        even = total_months // parts
        return [even] * (parts - 1) + [total_months - even * (parts - 1)]

    def _description(self, duties: list[str], job_position: int, skills: list[str]) -> str:
        """Two duty sentences, rotating through the role's duties so jobs don't repeat."""
        first = duties[(2 * job_position) % len(duties)]
        second = duties[(2 * job_position + 1) % len(duties)]
        a, b = self._rng.sample(skills, k=2)
        return " ".join(
            duty.format(
                a=a,
                b=b,
                n=self._rng.randint(5, 60),
                area=self._rng.choice(self._vocabulary.product_areas),
            )
            for duty in (first, second)
        )

    def _company(self) -> str:
        vocabulary = self._vocabulary
        if self._rng.random() < vocabulary.product_company_rate:
            return self._rng.choice(vocabulary.product_companies)
        return self._rng.choice(vocabulary.service_companies)

    def _city(self) -> str:
        cities = self._vocabulary.cities
        option = self._rng.choices(cities, weights=[city.weight for city in cities])[0]
        if option.spellings and self._rng.random() < self._vocabulary.rates.alternate_city_spelling:
            return self._rng.choice(option.spellings)
        return option.name


def _shift(month: YearMonth, months: int) -> YearMonth:
    index = month.year * 12 + (month.month - 1) + months
    return YearMonth(index // 12, index % 12 + 1)
