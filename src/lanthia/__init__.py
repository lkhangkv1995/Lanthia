"""LANTHIA: LLM-based Agent Network for Transcriptomic Heterogeneity, Identity, and Annotation."""

from .backends import DemoBackend, OpenAIBackend
from .calibrator import CalibratorAgent, CalibrationResult
from .schemas import AnalysisConfig, AnalysisPlan, Annotation, Decision, parse_note
from .workflow import LANTHIA, RunResult
from .simulation import KITS, SyntheticKit, simulate_kit
from .benchmark import offline_separability_diagnostic, run_lanthia_benchmark
from .ablation import run_agent_ablation
from .hypotheses import HypothesisConfig, run_hypothesis_benchmark

from .blind_programs import BlindProgramConfig, run_blind_program_benchmark

from .knowledge import MarkerKnowledge, KnowledgeConfig
from .knowledge_benchmark import run_knowledge_benchmark

from ._version import __version__

__all__ = [
    "AnalysisConfig", "AnalysisPlan", "Annotation", "Decision", "DemoBackend",
    "OpenAIBackend", "LANTHIA", "RunResult", "CalibratorAgent", "CalibrationResult", "parse_note",
    "MarkerKnowledge", "KnowledgeConfig", "run_knowledge_benchmark", "KITS", "SyntheticKit", "simulate_kit", "offline_separability_diagnostic",
    "run_lanthia_benchmark", "run_agent_ablation", "HypothesisConfig", "run_hypothesis_benchmark", "BlindProgramConfig", "run_blind_program_benchmark",
]


# Public real-data interface (v0.4.0 baseline; no change to frozen scorer).
from .ollama import OllamaBackend
from .real_data import AnnotationResult, annotate_adata, prepare_plan
__all__ += ['OllamaBackend', 'AnnotationResult', 'annotate_adata', 'prepare_plan']
