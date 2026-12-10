"""The candidate profiles the tools serve, and the search index over them."""

from __future__ import annotations

from collections.abc import Iterator, Sequence

from hiresense.profile_normalization import NormalizedProfile
from hiresense.retrieval import ProfileSearchIndex


class ProfileCatalog:
    def __init__(
        self, profiles: Sequence[NormalizedProfile], search_index: ProfileSearchIndex
    ) -> None:
        self._profiles = {profile.id: profile for profile in profiles}
        if len(self._profiles) != len(profiles):
            raise ValueError("profile ids must be unique")
        search_index.build([profile.profile for profile in profiles])
        self.search_index = search_index

    def __len__(self) -> int:
        return len(self._profiles)

    def __contains__(self, profile_id: object) -> bool:
        return profile_id in self._profiles

    def __iter__(self) -> Iterator[NormalizedProfile]:
        return iter(self._profiles.values())

    def get(self, profile_id: str) -> NormalizedProfile | None:
        return self._profiles.get(profile_id)
