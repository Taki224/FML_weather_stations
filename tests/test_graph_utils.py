"""Unit tests for spatial graph construction utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from gtvmin_fl.graph_utils import (
    calculate_edge_weights,
    calculate_haversine_matrix,
    create_delaunay_graph,
    create_knn_graph,
    graph_summary,
)


def _sample_finland_coords() -> pd.DataFrame:
    # 5 real Finnish cities: Helsinki, Espoo (close to Helsinki), Tampere, Turku, Rovaniemi (far north)
    return pd.DataFrame(
        {
            "latitude": [60.1699, 60.2055, 61.4978, 60.4518, 66.5039],
            "longitude": [24.9384, 24.6559, 23.7610, 22.2666, 25.7294],
        },
        index=pd.Index([1, 2, 3, 4, 5], name="station_id"),
    )


def test_haversine_known_distances_and_properties() -> None:
    coords = _sample_finland_coords()
    D = calculate_haversine_matrix(coords)

    assert D.shape == (5, 5)
    np.testing.assert_allclose(D, D.T, atol=1e-12)
    np.testing.assert_allclose(np.diag(D), 0.0, atol=1e-12)

    # Helsinki <-> Espoo is ~16 km
    assert 14.0 < D[0, 1] < 18.0
    # Helsinki <-> Rovaniemi is ~705 km
    assert 695.0 < D[0, 4] < 715.0


def test_delaunay_linear_cutoff_isolates_far_station() -> None:
    coords = _sample_finland_coords()
    A_cutoff = create_delaunay_graph(coords, weighting="linear_cutoff", cutoff_km=60.0)

    np.testing.assert_allclose(A_cutoff, A_cutoff.T)
    np.testing.assert_allclose(np.diag(A_cutoff), 0.0)
    assert np.all(A_cutoff >= 0.0)

    # Only Helsinki <-> Espoo is within 60 km
    assert A_cutoff[0, 1] > 40.0
    assert A_cutoff[4].sum() == 0.0  # Rovaniemi is isolated

    summary = graph_summary(A_cutoff)
    assert summary["n_edges"] == 1
    assert summary["isolated_nodes"] == 3  # Tampere, Turku, Rovaniemi


def test_delaunay_exponential_has_no_isolated_nodes() -> None:
    coords = _sample_finland_coords()
    A_exp = create_delaunay_graph(coords, weighting="exponential", length_scale_km=60.0)

    np.testing.assert_allclose(A_exp, A_exp.T)
    np.testing.assert_allclose(np.diag(A_exp), 0.0)
    summary = graph_summary(A_exp)
    assert summary["isolated_nodes"] == 0
    assert summary["connected_components"] == 1


def test_knn_graph_properties() -> None:
    coords = _sample_finland_coords()
    A_knn = create_knn_graph(coords, k=2, weighting="uniform")

    np.testing.assert_allclose(A_knn, A_knn.T)
    np.testing.assert_allclose(np.diag(A_knn), 0.0)
    degrees = (A_knn > 0).sum(axis=1)
    assert np.all(degrees >= 2)
    assert set(np.unique(A_knn)).issubset({0.0, 1.0})


def test_invalid_arguments_raise() -> None:
    coords = _sample_finland_coords()
    with pytest.raises(ValueError):
        create_knn_graph(coords, k=0)
    with pytest.raises(ValueError):
        create_knn_graph(coords, k=5)
    with pytest.raises(ValueError):
        calculate_edge_weights(np.zeros((2, 2)), scheme="exponential", length_scale_km=-5.0)
