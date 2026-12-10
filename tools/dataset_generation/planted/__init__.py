"""All hand-written profiles, grouped by the brief they were written for."""

from __future__ import annotations

from tools.dataset_generation.planted import (
    b1_backend_java_kafka,
    b2_data_and_ai,
    b3_payments_engineering_manager,
    b4_staff_ml_inference,
    b5_site_reliability,
    data_quality_cases,
)
from tools.dataset_generation.planting import PlantedProfile

ALL_PLANTED: tuple[PlantedProfile, ...] = (
    *b1_backend_java_kafka.PLANTED,
    *b2_data_and_ai.PLANTED,
    *b3_payments_engineering_manager.PLANTED,
    *b4_staff_ml_inference.PLANTED,
    *b5_site_reliability.PLANTED,
    *data_quality_cases.PLANTED,
)
