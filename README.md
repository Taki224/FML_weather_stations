# Spatial Regularization in Federated Learning (GTVMin)

**Predicting Air Temperature Across 203 Finnish Meteorological Institute (FMI) Weather Stations via Network Consensus**

[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-18%20passing-brightgreen.svg)](tests/)

---

## Introduction

In real-world **Federated Learning (FL)** deployments—such as geographically distributed weather stations—individual clients often hold noisy, sensor-incomplete, or seasonally skewed local datasets. Training independent local models leads to severe overfitting under seasonal distribution shifts, while centralizing raw observations into a single global model sacrifices data locality and ignores microclimatic variation.

This project implements a decentralized **Graph Total Variation Minimization (GTVMin)** framework over **7.9 million meteorological observations** from **203 Finnish Meteorological Institute (FMI) weather stations** spanning Finland's autumn-to-winter transition (October 2023 – January 2024). By connecting stations into a geographic graph and penalizing parameter divergence between spatial neighbors, each station learns a personalized local model regularized by regional consensus **without ever sharing raw sensor data**.

### Key Highlights
- **70.6% reduction in out-of-sample Test MSE** compared to isolated local training (`6.23 → 1.83` standardized MSE; `15.7°C → 8.5°C` RMSE) using smooth exponential-decay Delaunay regularization, matching centralized global-model accuracy on validation (`1.1765` vs. `1.1768`).
- **End-to-end reproducible pipeline**: FMI WFS data downloader, leakage-free chronological preprocessing, multi-topology spatial graph builders, dual-solver Gauss-Seidel Block Coordinate Descent (BCD), automated hyperparameter sweeps, visualization suite, and 18 unit/integration tests.
- **Real-world ML engineering rigor**: Prevents thermodynamic feature leakage (omitting Dew-point temperature and Relative humidity), enforces strictly causal train-only imputation and global standardization, handles zero-variance Arctic sensor stations cleanly, and evaluates all models under identical macro-station and pooled metrics.

---

## Methodology

### 1. Dataset & Leakage-Free Preprocessing
- **Source**: FMI Open Data WFS (`fmi::observations::weather::multipointcoverage`), bounding box `19,59,32,72` (Finland), 10-minute cadence from **2023-10-01 to 2024-01-01** (`~103M` raw long-format rows → `7,917,631` wide-format station-timestamp observations across `203` stations).
- **Target**: `Air temperature` (training mean `-0.20°C`, std `6.30°C`).
- **Predictors (10 features)**: `Cloud amount`, `Gust speed`, `Horizontal visibility`, `Precipitation amount`, `Precipitation intensity`, `Present weather (auto)`, `Pressure (msl)`, `Snow depth`, `Wind direction`, and `Wind speed`.
  - *Leakage prevention*: `Dew-point temperature` and `Relative humidity` are explicitly excluded because they are deterministically coupled to air temperature via the Magnus relation.
- **Chronological Split (60% / 20% / 20%)**:
  - **Train** (`4,750,578` rows): `2023-10-01` → `2023-11-25` (autumn cooling)
  - **Validation** (`1,583,526` rows): `2023-11-25` → `2023-12-13` (early winter)
  - **Test** (`1,583,527` rows): `2023-12-13` → `2024-01-01` (deep Arctic winter shift)
- **Zero-Leakage Imputation & Scaling**: Missing sensor readings are imputed strictly after splitting—per-station forward/backward fill inside train, strictly causal forward-fill across split boundaries (seeded from the previous split's last observation), and training-set column means as fallback. Features and target are globally standardized using training statistics so that neighbor parameter vectors $\mathbf{w}^{(i)}$ live in a shared physical coordinate space.

### 2. Spatial Graph Topologies
Each weather station $i \in \mathcal{V}$ is placed at its WGS84 coordinates and connected via pairwise Haversine great-circle distances $d_{\text{km}}(i, j)$. Three undirected spatial graphs are evaluated:

| Topology | Edges | Avg. Degree | Isolated Nodes | Components | Edge Weight $A_{i,j}$ |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Delaunay (60 km cutoff)** | 325 | 3.20 | 7 | 16 | $\max(0,\; 60 - d_{\text{km}}(i,j))$ |
| **Delaunay (Exp. decay, $\sigma=60$ km)** | 594 | 5.85 | 0 | 1 | $\exp(-d_{\text{km}}(i,j) / 60)$ |
| **$k$-NN ($k=3$, uniform)** | 399 | 3.93 | 0 | 2 | $1.0$ (symmetrized union) |

![FMI Weather Station Spatial Graph Topologies](assets/station_graphs.png)

### 3. GTVMin Optimization & Block Coordinate Descent
Each station $i$ learns a linear model $\hat{y} = (\mathbf{w}^{(i)})^\top \mathbf{x} + b_i$ by jointly minimizing local Mean Squared Error (MSE) plus a quadratic Graph Total Variation penalty on feature weights (keeping local intercepts $b_i$ unpenalized to preserve local temperature offsets):

$$\min_{\{(\mathbf{w}^{(i)}, b_i)\}_{i=1}^{n}} \;\sum_{i=1}^{n} \frac{1}{m_i}\bigl\|X_i \mathbf{w}^{(i)} + b_i \mathbf{1} - \mathbf{y}_i\bigr\|_2^2 \;+\; \alpha \sum_{\{i,j\}\in\mathcal{E}} A_{i,j} \bigl\|\mathbf{w}^{(i)} - \mathbf{w}^{(j)}\bigr\|_2^2$$

Holding neighbors fixed, node $i$ forms its weighted neighbor consensus message $\bar{\mathbf{w}}^{(i)} = \frac{1}{d_i}\sum_{j \in \mathcal{N}(i)} A_{i,j} \mathbf{w}^{(j)}$ (with $d_i = \sum_j A_{i,j}$) and performs an exact closed-form Gauss-Seidel block update:

$$(\mathbf{w}^{(i)}, b_i) \leftarrow \arg\min_{\mathbf{w}, b} \left( \bigl\|X_i \mathbf{w} + b\mathbf{1} - \mathbf{y}_i\bigr\|_2^2 + (m_i \alpha d_i) \bigl\|\mathbf{w} - \bar{\mathbf{w}}^{(i)}\bigr\|_2^2 \right)$$

Because the global objective is convex quadratic and bounded below, and each connected local subproblem is strictly convex, Gauss-Seidel BCD guarantees monotonic non-increasing convergence to the global optimum. Two mathematically identical solvers are provided and verified equivalent to $< 10^{-9}$ in unit tests:
1. **`normal_eq` (default)**: Precomputes per-station $(p+1)\times(p+1)$ Gram sufficient statistics $X_i^\top X_i$ and $X_i^\top \mathbf{y}_i$ once, solving each block update in $O(p^3)$ microseconds (enabling full 27-run $\alpha$ sweeps in seconds).
2. **`augmentation`**: Explicitly augments $X_i$ with $\bigl[\sqrt{m_i \alpha d_i}\, I,\; \mathbf{0}\bigr]$ and $\mathbf{y}_i$ with $\sqrt{m_i \alpha d_i}\,\bar{\mathbf{w}}^{(i)}$, solved directly via `sklearn.linear_model.LinearRegression(fit_intercept=False)`.

---

## Experimental Results

All systems are evaluated identically across all 203 stations on the held-out **Test set (Dec 13, 2023 – Jan 1, 2024)**. Regularization weights $\alpha \in \{0.01, 0.1, 1, 5, 10, 50, 100, 500, 1000\}$ are selected per topology by minimizing Validation Macro MSE.

| System | Selected $\alpha$ | Train Macro MSE | Val Macro MSE | Test Macro MSE | Test Pooled MSE | Test Median Station MSE | Test Macro RMSE (°C) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Local-only Baseline** | $0$ | **0.3821** | 2.9254 | 6.2329 | 4.2630 | 1.5789 | 15.74°C |
| **FL Delaunay (60 km cutoff)** | $1$ | 0.4203 | 1.2304 | 2.2976 | 1.9273 | 1.5675 | 9.55°C |
| **FL $k$-NN ($k=3$, uniform)** | $10$ | 0.4236 | 1.1998 | 1.8685 | 1.6667 | 1.4564 | 8.62°C |
| **FL Delaunay (Exp. decay)** | $5$ | 0.4181 | **1.1765** | 1.8346 | 1.5423 | 1.4562 | 8.54°C |
| **Global Shared Model** *(centralized)* | $\infty$ | 0.6519 | 1.1768 | **1.5681** | **1.3763** | **1.0763** | **7.89°C** |

![End-to-End Model Comparison and Per-Station Error Distribution](assets/model_comparison.png)

### Regularization Sensitivity ($\alpha$ Sweep) & Convergence

![GTVMin Hyperparameter Sweep Across Graph Topologies](assets/alpha_sweep.png)

![Gauss-Seidel Block Coordinate Descent Convergence Diagnostics](assets/convergence.png)

### Key Findings & Analysis
1. **Spatial consensus prevents catastrophic local overfitting**: Isolated local models achieve the lowest training MSE (`0.3821`) but collapse on winter test data (`6.2329` macro MSE, with worst-case stations exceeding `200+` MSE). GTVMin cuts Test Macro MSE by **63%–71%** and eliminates the heavy tail of poorly generalizing stations—while keeping all raw observations strictly local.
2. **Graph connectivity critically impacts sparse geographic regions**: Applying a hard 60 km distance cutoff to Delaunay triangulation leaves **7 remote stations in Lapland and eastern Finland completely isolated** ($d_i = 0$). Those 7 unregularized stations suffer a mean Test MSE of **`6.7240`** versus **`2.1395`** across the 196 connected stations. Replacing the hard cutoff with smooth exponential decay ($\sigma = 60$ km) yields a single connected component (`0` isolated stations), achieves the **lowest Validation MSE overall (`1.1765`)**, and improves Test MSE from `2.2976` to `1.8346` (`1.5423` pooled, `7.83°C` pooled RMSE).
3. **Rapid monotonic BCD convergence**: Across all three topologies, the exact global GTVMin objective drops by >95% within the first **5–10 Gauss-Seidel iterations**, driving validation MSE from `2.93` down to `~1.18` with negligible communication overhead.
4. **Why unpenalized local intercepts diverge from the Global Shared Model under seasonal shift**: Even as $\alpha \to 1000$, GTVMin does not collapse onto the Global Shared Model's test MSE (`1.57`) because local intercepts $b_i$ remain unpenalized. While unpenalized intercepts capture station-specific microclimate offsets during validation (`1.1765` vs `1.1768`), the sharp Arctic temperature drop in late December shifts station means relative to their Oct–Nov training baselines.
5. **Handling real-world missing sensors cleanly**: One Arctic station (`Utsjoki Kevo Kevojärvi`, FMISID `126737`) reported only air temperature with all 10 predictor sensors absent. Masking zero-variance columns during local OLS initialization prevents IEEE-754 floating-point noise from producing ill-conditioned weights and allows GTVMin to cleanly transfer neighboring stations' physical models to it.

---

## End-to-End Quickstart

### Prerequisites
- Python `>= 3.12`
- [`uv`](https://docs.astral.sh/uv/) (recommended) or `pip`

### 1. Installation
```bash
git clone https://github.com/Taki224/FML_weather_stations.git
cd FML_weather_stations

# Install package and dev dependencies (pytest, ipykernel)
uv sync --extra dev
```

### 2. Download FMI Weather Observations
Because the 3-month dataset is ~8.9 GB (103M long-format rows), it is excluded from git. Download it directly from the FMI Open Data WFS API using the included chunked downloader:

```bash
# Quick 1-hour smoke test (~1 MB)
uv run python scripts/download_fmi_data.py \
  --start 2023-12-31T23:00:00Z \
  --end   2024-01-01T00:00:00Z \
  --timeseries \
  --print-stations \
  --out data/fmi_sample.csv

# Full 3-month benchmark dataset (October 2023 – January 2024, chunked into 6-hour windows)
uv run python scripts/download_fmi_data.py \
  --start 2023-10-01T00:00:00Z \
  --end   2024-01-01T00:00:00Z \
  --timeseries \
  --chunk-minutes 360 \
  --out data/data.csv
```

### 3. Run the End-to-End Experiment Pipeline
```bash
# Run full alpha sweep, cache pivoted wide table for fast reruns, export JSON & plots
uv run gtvmin-fl \
  --data-path data/data.csv \
  --cache-path data/wide_cache.pkl \
  --sweep \
  --max-iter 200 \
  --plot-dir assets \
  --results-json data/results.json \
  --verbose
```

To run a single fixed $\alpha$ using the explicit `scikit-learn` data-augmentation solver:
```bash
uv run gtvmin-fl \
  --data-path data/data.csv \
  --cache-path data/wide_cache.pkl \
  --alpha 5.0 \
  --solver augmentation
```

### 4. Run the Test Suite
```bash
uv run pytest -v
```

### 5. Interactive Station Graph Notebook
Explore the FMI station spatial graphs interactively in [`notebooks/visualise_graph.ipynb`](notebooks/visualise_graph.ipynb).

---

## Project Structure

```text
.
├── README.md
├── LICENSE
├── pyproject.toml                  # Package metadata, dependencies, CLI entrypoint
├── src/gtvmin_fl/
│   ├── config.py                   # Feature definitions, physical constants, defaults
│   ├── data_loader.py              # Streaming CSV loader, causal imputation, global scaling
│   ├── graph_utils.py              # Haversine distances, Delaunay & k-NN graph builders
│   ├── models.py                   # Baselines, Gram & augmentation GTVMin BCD solvers, sweeps
│   ├── visualization.py            # Publication-quality matplotlib figures
│   └── cli.py                      # End-to-end CLI (`gtvmin-fl` / `python -m gtvmin_fl`)
├── scripts/
│   └── download_fmi_data.py        # Chunked FMI Open Data WFS downloader
├── notebooks/
│   └── visualise_graph.ipynb       # Spatial station network exploration notebook
├── tests/
│   ├── test_data_loader.py         # Station alignment, chronological split & zero-leakage tests
│   ├── test_graph_utils.py         # Haversine accuracy, symmetry & topology unit tests
│   └── test_models.py              # Monotonic convergence, solver equivalence & E2E CLI tests
├── assets/                         # Generated figures embedded in this README
└── docs/
    ├── Project_report_v3.tex       # Original submitted course technical report (LaTeX)
    ├── FML_Presentation.tex        # Project presentation slides (Beamer LaTeX)
    └── fml_presentation.pdf        # Compiled presentation slides
```

> **Note on academic report vs. updated codebase**: [`docs/Project_report_v3.tex`](docs/Project_report_v3.tex) is preserved unchanged as originally submitted for the *Federated Machine Learning* course. During portfolio refactoring, several methodological improvements were implemented in `src/gtvmin_fl/`—fixing a station-to-adjacency index alignment bug, eliminating pre-split imputation leakage, unifying macro vs. pooled evaluation metrics, guarding against zero-variance sensor stations, and adding exponential-decay Delaunay weighting and full $\alpha$ sweeps. All metrics and plots reported above are generated directly from the verified refactored codebase.

---

## Future Work
- **Non-linear local models**: Extend GTVMin from linear regression to random Fourier features, kernel ridge regression, or shallow MLPs to capture non-linear atmospheric dynamics.
- **Regularized intercepts & seasonal features**: Add cyclic time-of-day / day-of-year encodings or weakly regularized local intercepts to handle sharp seasonal mean shifts.
- **Data-driven graph learning**: Learn edge weights adaptively from empirical cross-station climatic correlation rather than purely geographic distance (e.g., separating coastal vs. inland microclimates).

## References
- A. Jung, *Federated Learning: From Theory to Practice*, Springer, 2026 ([arXiv:2505.19183](https://arxiv.org/abs/2505.19183)).
- Finnish Meteorological Institute (FMI) Open Data WFS (`fmiopendata`).

## License
This project is licensed under the [MIT License](LICENSE).
