"""Metode de combinare a prognozelor (Faza 5): Horizon Blending, DMA, Stacking si Prediction Pools."""

from inflation_ro.ensembling.convex_stacking import (
    combine_convex_stacking,
    combine_equal_trimmed,
    combine_inverse_rmse,
    fit_convex_stacking_weights,
)
from inflation_ro.ensembling.dma import DynamicModelAveraging, combine_dma
from inflation_ro.ensembling.horizon_blend import combine_horizon_blend, horizon_blend_weights
from inflation_ro.ensembling.prediction_pools import combine_prediction_pool, fit_optimal_pool_weights

__all__ = [
    "DynamicModelAveraging",
    "combine_convex_stacking",
    "combine_dma",
    "combine_equal_trimmed",
    "combine_horizon_blend",
    "combine_inverse_rmse",
    "combine_prediction_pool",
    "fit_convex_stacking_weights",
    "fit_optimal_pool_weights",
    "horizon_blend_weights",
]
