"""Persistence in SQLite: runs, requirements, verdicts and the trace.

The rest of the system uses the repositories and the models they return; only this
package writes SQL.
"""

from hiresense.storage.approval_repository import (
    ApprovalRefusedError,
    ApprovalRepository,
    IssuedApproval,
)
from hiresense.storage.assessment_repository import (
    AssessmentRepository,
    SecondOpinionNotAllowedError,
)
from hiresense.storage.database import SCHEMA_VERSION, Database, SchemaVersionError
from hiresense.storage.feedback_repository import FeedbackRepository, StoredFeedback
from hiresense.storage.idempotency_repository import (
    IdempotencyRepository,
    InProgress,
    KeyReusedError,
    Replay,
    Reservation,
    Reserved,
    request_fingerprint,
)
from hiresense.storage.requirement_repository import (
    RequirementChangeError,
    RequirementRepository,
    RequirementStatus,
)
from hiresense.storage.run_repository import RunNotFoundError, RunRepository
from hiresense.storage.shortlist_repository import ShortlistRepository
from hiresense.storage.trace_step_repository import TraceStepRepository

__all__ = [
    "SCHEMA_VERSION",
    "ApprovalRefusedError",
    "ApprovalRepository",
    "AssessmentRepository",
    "Database",
    "FeedbackRepository",
    "IdempotencyRepository",
    "InProgress",
    "IssuedApproval",
    "KeyReusedError",
    "Replay",
    "RequirementChangeError",
    "RequirementRepository",
    "RequirementStatus",
    "Reservation",
    "Reserved",
    "RunNotFoundError",
    "RunRepository",
    "SchemaVersionError",
    "SecondOpinionNotAllowedError",
    "ShortlistRepository",
    "StoredFeedback",
    "TraceStepRepository",
    "request_fingerprint",
]
