"""Evaluation, calibration, detectability, and benchmark metrics for LUNARIS-VISION."""
from ml.evaluation.benchmark import benchmark_inference_method
from ml.evaluation.confidence import CalibratorEntry, ConfidenceAssessment, DetectionConfidenceIntelligence
from ml.evaluation.detectability import DetectabilityBandRecord, DetectabilityEvaluation, DetectabilityRegistry
from ml.evaluation.metrics import compute_calibration_ece, evaluate_detections

__all__ = [
    "CalibratorEntry",
    "ConfidenceAssessment",
    "DetectabilityBandRecord",
    "DetectabilityEvaluation",
    "DetectabilityRegistry",
    "DetectionConfidenceIntelligence",
    "benchmark_inference_method",
    "compute_calibration_ece",
    "evaluate_detections",
]
