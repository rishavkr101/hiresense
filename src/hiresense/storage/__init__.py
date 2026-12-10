"""Persistence in SQLite: runs, requirements, verdicts and the trace.

The rest of the system uses the repositories and the models they return; only this
package writes SQL.
"""

from hiresense.storage.assessment_repository import (
    AssessmentRepository,
    SecondOpinionNotAllowedError,
)
from hiresense.storage.database import SCHEMA_VERSION, Database, SchemaVersionError
from hiresense.storage.requirement_repository import RequirementRepository, RequirementStatus
from hiresense.storage.run_repository import RunNotFoundError, RunRepository
from hiresense.storage.trace_step_repository import TraceStepRepository

__all__ = [
    "SCHEMA_VERSION",
    "AssessmentRepository",
    "Database",
    "RequirementRepository",
    "RequirementStatus",
    "RunNotFoundError",
    "RunRepository",
    "SchemaVersionError",
    "SecondOpinionNotAllowedError",
    "TraceStepRepository",
]
