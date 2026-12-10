"""The answer key (reference labels) and, later, the metrics computed against it."""

from hiresense.evaluation.reference_label_checker import (
    LabelProblem,
    ReferenceLabelChecker,
    quote_is_exact,
)
from hiresense.evaluation.reference_labels import (
    LabelFlag,
    LabelGrade,
    LabelSplit,
    ReferenceLabel,
    RequirementLabel,
    grade_range,
    read_reference_labels,
    write_reference_labels,
)
from hiresense.evaluation.reference_requirements import ReferenceBrief, ReferenceRequirements
from hiresense.evaluation.retrieval_metrics import ndcg_at_k, precision_at_k, recall_at_k
from hiresense.evaluation.system_metrics import (
    ListQuality,
    SystemRun,
    VerdictCheck,
    VerdictQuality,
    list_quality,
    median,
    percentile,
    verdict_quality,
)

__all__ = [
    "LabelFlag",
    "LabelGrade",
    "LabelProblem",
    "LabelSplit",
    "ListQuality",
    "ReferenceBrief",
    "ReferenceLabel",
    "ReferenceLabelChecker",
    "ReferenceRequirements",
    "RequirementLabel",
    "SystemRun",
    "VerdictCheck",
    "VerdictQuality",
    "grade_range",
    "list_quality",
    "median",
    "ndcg_at_k",
    "percentile",
    "precision_at_k",
    "quote_is_exact",
    "read_reference_labels",
    "recall_at_k",
    "verdict_quality",
    "write_reference_labels",
]
