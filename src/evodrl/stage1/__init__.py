"""Stage 1 (Evolve): Self-evolving black-box teacher portfolio & full-D_U annotation."""

from evodrl.stage1.annotate import AnnotationBundle, PortfolioAnnotator, fit_dev_calibrated_weights
from evodrl.stage1.evolve import (
    EvolutionResult,
    PortfolioEvolver,
    PortfolioOracleMetrics,
    compute_portfolio_oracle_metrics,
)
from evodrl.stage1.program import DecisionProgram, select_few_shot_examples

__all__ = [
    "AnnotationBundle",
    "DecisionProgram",
    "EvolutionResult",
    "PortfolioAnnotator",
    "PortfolioEvolver",
    "PortfolioOracleMetrics",
    "compute_portfolio_oracle_metrics",
    "fit_dev_calibrated_weights",
    "select_few_shot_examples",
]
