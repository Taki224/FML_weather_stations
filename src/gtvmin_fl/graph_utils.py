"""Spatial graph construction utilities for FMI weather station networks."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from scipy.spatial import Delaunay
from sklearn.metrics.pairwise import haversine_distances

from gtvmin_fl.config import DEFAULT_CUTOFF_KM, DEFAULT_EXP_SCALE_KM, DEFAULT_K_NEIGHBORS, EARTH_RADIUS_KM

WeightingScheme = Literal["linear_cutoff", "exponential", "uniform"]


def calculate_haversine_matrix(coords: pd.DataFrame) -> np.ndarray:
    """Compute pairwise Haversine great-circle distances (in km) between stations.

    Parameters
    ----------
    coords:
        DataFrame with ``latitude`` and ``longitude`` columns in decimal degrees.

    Returns
    -------
    np.ndarray
        Symmetric ``(n_nodes, n_nodes)`` distance matrix in kilometers with zeros on the diagonal.
    """
    coords_rad = np.radians(coords[["latitude", "longitude"]].to_numpy(dtype=np.float64))
    dist_matrix_km = haversine_distances(coords_rad, coords_rad) * EARTH_RADIUS_KM
    np.fill_diagonal(dist_matrix_km, 0.0)
    return dist_matrix_km


def calculate_edge_weights(
    dist_matrix_km: np.ndarray,
    scheme: WeightingScheme = "linear_cutoff",
    cutoff_km: float = DEFAULT_CUTOFF_KM,
    length_scale_km: float = DEFAULT_EXP_SCALE_KM,
) -> np.ndarray:
    """Compute pairwise spatial edge weights from a Haversine distance matrix.

    Supported schemes:
    - ``linear_cutoff``: ``A[i, j] = max(0, cutoff_km - dist(i, j))``
    - ``exponential``: ``A[i, j] = exp(-dist(i, j) / length_scale_km)``
    - ``uniform``: ``A[i, j] = 1.0``
    """
    if scheme == "linear_cutoff":
        weights = np.maximum(0.0, cutoff_km - dist_matrix_km)
    elif scheme == "exponential":
        if length_scale_km <= 0:
            raise ValueError("length_scale_km must be strictly positive.")
        weights = np.exp(-dist_matrix_km / length_scale_km)
    elif scheme == "uniform":
        weights = np.ones_like(dist_matrix_km, dtype=np.float64)
    else:
        raise ValueError(f"Unknown weighting scheme: {scheme!r}")

    np.fill_diagonal(weights, 0.0)
    return weights


def create_delaunay_graph(
    coords: pd.DataFrame,
    weighting: WeightingScheme = "linear_cutoff",
    cutoff_km: float = DEFAULT_CUTOFF_KM,
    length_scale_km: float = DEFAULT_EXP_SCALE_KM,
) -> np.ndarray:
    """Construct an undirected Delaunay Triangulation graph over station coordinates.

    Nodes are indexed in the exact row order of ``coords``.
    """
    points = coords[["longitude", "latitude"]].to_numpy(dtype=np.float64)
    n_nodes = len(points)
    if n_nodes < 3:
        raise ValueError("Delaunay triangulation requires at least 3 stations.")

    tri = Delaunay(points)
    adj_mask = np.zeros((n_nodes, n_nodes), dtype=np.float64)
    for simplex in tri.simplices:
        for a, b in ((0, 1), (1, 2), (2, 0)):
            u, v = simplex[a], simplex[b]
            adj_mask[u, v] = 1.0
            adj_mask[v, u] = 1.0

    dist_matrix = calculate_haversine_matrix(coords)
    weights = calculate_edge_weights(
        dist_matrix,
        scheme=weighting,
        cutoff_km=cutoff_km,
        length_scale_km=length_scale_km,
    )
    return adj_mask * weights


def create_knn_graph(
    coords: pd.DataFrame,
    k: int = DEFAULT_K_NEIGHBORS,
    weighting: WeightingScheme = "uniform",
    cutoff_km: float = DEFAULT_CUTOFF_KM,
    length_scale_km: float = DEFAULT_EXP_SCALE_KM,
) -> np.ndarray:
    """Construct a symmetrized (union) k-Nearest Neighbors graph using Haversine distances.

    Nodes are indexed in the exact row order of ``coords``.
    """
    n_nodes = len(coords)
    if k < 1 or k >= n_nodes:
        raise ValueError(f"k must satisfy 1 <= k < n_nodes ({n_nodes}), got k={k}.")

    dist_matrix = calculate_haversine_matrix(coords)
    adj_mask = np.zeros((n_nodes, n_nodes), dtype=np.float64)

    for i in range(n_nodes):
        # Index 0 is self (distance 0); take next k closest neighbors
        nearest_indices = np.argsort(dist_matrix[i])[1 : k + 1]
        adj_mask[i, nearest_indices] = 1.0
        adj_mask[nearest_indices, i] = 1.0

    weights = calculate_edge_weights(
        dist_matrix,
        scheme=weighting,
        cutoff_km=cutoff_km,
        length_scale_km=length_scale_km,
    )
    return adj_mask * weights


def graph_summary(A: np.ndarray) -> dict[str, float | int]:
    """Compute structural summary statistics for an undirected weighted adjacency matrix."""
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("Adjacency matrix must be square.")

    n_nodes = A.shape[0]
    binary = (A > 0).astype(np.int8)
    degrees = binary.sum(axis=1)
    n_edges = int(binary.sum() // 2)
    n_isolated = int((degrees == 0).sum())
    n_components, _ = connected_components(binary, directed=False)

    return {
        "n_nodes": n_nodes,
        "n_edges": n_edges,
        "isolated_nodes": n_isolated,
        "connected_components": int(n_components),
        "avg_degree": float(degrees.mean()),
        "avg_weighted_degree": float(A.sum(axis=1).mean()),
    }
