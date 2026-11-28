"""Graph Total Variation Minimization (GTVMin) Federated Learning for weather prediction."""

from gtvmin_fl.config import FEATURES, TARGET, SplitRatios
from gtvmin_fl.data_loader import (
    PreprocessedDataset,
    group_station_arrays,
    load_and_preprocess_data,
    preprocess_dataframe,
)
from gtvmin_fl.graph_utils import (
    calculate_edge_weights,
    calculate_haversine_matrix,
    create_delaunay_graph,
    create_knn_graph,
    graph_summary,
)
from gtvmin_fl.models import (
    EvaluationMetrics,
    GTVMinResult,
    compute_gtvmin_objective,
    evaluate_global_model,
    evaluate_models,
    run_alpha_sweep,
    train_global_model,
    train_gtvmin_fl,
    train_local_models,
)

__all__ = [
    "FEATURES",
    "TARGET",
    "SplitRatios",
    "PreprocessedDataset",
    "EvaluationMetrics",
    "GTVMinResult",
    "load_and_preprocess_data",
    "preprocess_dataframe",
    "group_station_arrays",
    "calculate_haversine_matrix",
    "calculate_edge_weights",
    "create_delaunay_graph",
    "create_knn_graph",
    "graph_summary",
    "train_local_models",
    "train_global_model",
    "train_gtvmin_fl",
    "evaluate_models",
    "evaluate_global_model",
    "compute_gtvmin_objective",
    "run_alpha_sweep",
]
