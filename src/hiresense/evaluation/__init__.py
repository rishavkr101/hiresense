"""The answer key (reference labels) and, later, the metrics computed against it."""

from hiresense.evaluation.reference_label_checker import (
    LabelProblem,
    ReferenceLabelChecker,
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

__all__ = [
    "LabelFlag",
    "LabelGrade",
    "LabelProblem",
    "LabelSplit",
    "ReferenceBrief",
    "ReferenceLabel",
    "ReferenceLabelChecker",
    "ReferenceRequirements",
    "RequirementLabel",
    "grade_range",
    "ndcg_at_k",
    "precision_at_k",
    "read_reference_labels",
    "recall_at_k",
    "write_reference_labels",
]
