"""Hierarchical Risk Parity (HRP) and covariance shrinkage solvers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform

LinkageMethod = Literal["single", "complete", "average", "ward"]
CovMethod = Literal["sample", "ewma", "ledoit_wolf", "shrunk_ewma"]
RiskMeasure = Literal["variance", "semivariance"]

VALID_LINKAGE_METHODS: tuple[str, ...] = ("single", "complete", "average", "ward")
VALID_COV_METHODS: tuple[str, ...] = ("sample", "ewma", "ledoit_wolf", "shrunk_ewma")
VALID_RISK_MEASURES: tuple[str, ...] = ("variance", "semivariance")


@dataclass(frozen=True)
class HRPResult:
    """Output of a single-period Hierarchical Risk Parity optimization."""

    weights: np.ndarray
    ordered_indices: np.ndarray
    linkage_matrix: np.ndarray
    shrinkage_intensity: float | None = None


def ledoit_wolf_shrinkage(
    returns: np.ndarray,
    min_var: float = 1e-10,
) -> tuple[np.ndarray, float]:
    """Compute the analytical Ledoit-Wolf (2004) shrunk covariance matrix toward scaled identity.

    Uses the exact finite-sample formula shrinking the sample covariance ``S`` toward
    ``mu * I``, where ``mu = trace(S) / N``. Pure NumPy implementation with zero external
    ML dependencies.
    """
    x = np.asarray(returns, dtype=float)
    if x.ndim != 2:
        raise ValueError("returns must be a 2D array of shape (n_obs, n_assets)")
    n_obs, n_assets = x.shape
    if n_obs < 2:
        raise ValueError("returns must have at least 2 observations")
    if n_assets < 1:
        raise ValueError("returns must have at least 1 asset")

    centered = x - np.mean(x, axis=0, keepdims=True)
    # Use 1/n_obs MLE scaling per Ledoit-Wolf (2004) asymptotic derivation
    sample_cov = (centered.T @ centered) / float(n_obs)
    sample_cov = 0.5 * (sample_cov + sample_cov.T)

    if n_assets == 1:
        cov_1 = np.maximum(sample_cov, min_var)
        return cov_1, 0.0

    mu = float(np.trace(sample_cov)) / float(n_assets)
    target = mu * np.eye(n_assets, dtype=float)

    delta = float(np.sum((sample_cov - target) ** 2)) / float(n_assets)
    if delta <= 1e-16:
        diag = np.clip(np.diag(sample_cov), min_var, None)
        np.fill_diagonal(sample_cov, diag)
        return sample_cov, 1.0

    sq = centered**2
    phi_mat = (sq.T @ sq) / float(n_obs) - sample_cov**2
    phi = float(np.sum(phi_mat)) / float(n_obs * n_assets)

    shrinkage = float(np.clip(phi / delta, 0.0, 1.0))
    shrunk = shrinkage * target + (1.0 - shrinkage) * sample_cov
    shrunk = 0.5 * (shrunk + shrunk.T)
    diag = np.clip(np.diag(shrunk), min_var, None)
    np.fill_diagonal(shrunk, diag)
    return shrunk, shrinkage


def estimate_covariance(
    returns: np.ndarray,
    method: CovMethod = "sample",
    ewma_span: int | None = None,
    min_var: float = 1e-10,
) -> tuple[np.ndarray, float | None]:
    """Estimate a symmetric positive-semidefinite covariance matrix from a return window."""
    if method not in VALID_COV_METHODS:
        raise ValueError(f"cov_method must be one of {VALID_COV_METHODS}")
    if min_var <= 0.0:
        raise ValueError("min_var must be strictly positive")

    x = np.asarray(returns, dtype=float)
    if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] < 1:
        raise ValueError("returns must be a 2D array with at least 2 rows and 1 column")

    n_obs, n_assets = x.shape

    if method == "ledoit_wolf":
        return ledoit_wolf_shrinkage(x, min_var=min_var)

    if method == "ewma":
        span = ewma_span if ewma_span is not None else max(2, n_obs // 2)
        if span < 2:
            raise ValueError("ewma_span must be at least 2")
        alpha = 2.0 / (float(span) + 1.0)
        # Exponential weights ordered oldest -> newest
        exponents = np.arange(n_obs - 1, -1, -1, dtype=float)
        raw_w = (1.0 - alpha) ** exponents
        weights = raw_w / np.sum(raw_w)
        mean_vec = np.sum(x * weights[:, None], axis=0, keepdims=True)
        centered = x - mean_vec
        denom = max(1e-12, 1.0 - float(np.sum(weights**2)))
        cov = ((centered * weights[:, None]).T @ centered) / denom
        cov = 0.5 * (cov + cov.T)
        diag = np.clip(np.diag(cov), min_var, None)
        np.fill_diagonal(cov, diag)
        return cov, None

    if method == "shrunk_ewma":
        span = ewma_span if ewma_span is not None else max(2, n_obs // 2)
        if span < 2:
            raise ValueError("ewma_span must be at least 2")
        alpha = 2.0 / (float(span) + 1.0)
        exponents = np.arange(n_obs - 1, -1, -1, dtype=float)
        raw_w = (1.0 - alpha) ** exponents
        weights = raw_w / np.sum(raw_w)
        t_eff = max(2.0, 1.0 / float(np.sum(weights**2)))
        mean_vec = np.sum(x * weights[:, None], axis=0, keepdims=True)
        centered = x - mean_vec
        sample_cov = (centered * weights[:, None]).T @ centered
        sample_cov = 0.5 * (sample_cov + sample_cov.T)

        if n_assets == 1:
            cov_1 = np.maximum(sample_cov, min_var)
            return cov_1, 0.0

        mu = float(np.trace(sample_cov)) / float(n_assets)
        target = mu * np.eye(n_assets, dtype=float)
        delta = float(np.sum((sample_cov - target) ** 2)) / float(n_assets)
        if delta <= 1e-16:
            diag = np.clip(np.diag(sample_cov), min_var, None)
            np.fill_diagonal(sample_cov, diag)
            return sample_cov, 1.0

        sq = centered**2
        phi_mat = ((sq * weights[:, None]).T @ sq) - sample_cov**2
        phi = float(np.sum(phi_mat)) / (t_eff * float(n_assets))
        shrinkage = float(np.clip(phi / delta, 0.0, 1.0))
        shrunk = shrinkage * target + (1.0 - shrinkage) * sample_cov
        shrunk = 0.5 * (shrunk + shrunk.T)
        diag = np.clip(np.diag(shrunk), min_var, None)
        np.fill_diagonal(shrunk, diag)
        return shrunk, shrinkage

    # Standard unbiased sample covariance
    centered = x - np.mean(x, axis=0, keepdims=True)
    cov = (centered.T @ centered) / float(n_obs - 1)
    cov = 0.5 * (cov + cov.T)
    diag = np.clip(np.diag(cov), min_var, None)
    np.fill_diagonal(cov, diag)
    return cov, None


def cov_to_corr(cov: np.ndarray, min_std: float = 1e-12) -> np.ndarray:
    """Convert a covariance matrix to a clean symmetric correlation matrix in [-1, 1]."""
    cov_arr = np.asarray(cov, dtype=float)
    std = np.sqrt(np.clip(np.diag(cov_arr), min_std**2, None))
    inv_std = 1.0 / std
    corr = cov_arr * np.outer(inv_std, inv_std)
    corr = 0.5 * (corr + corr.T)
    np.fill_diagonal(corr, 1.0)
    return np.clip(corr, -1.0, 1.0)


def _cluster_variance(cov: np.ndarray, items: list[int]) -> float:
    """Compute inverse-variance portfolio variance for a cluster of asset indices."""
    sub_cov = cov[np.ix_(items, items)]
    diag = np.clip(np.diag(sub_cov), 1e-12, None)
    ivp = 1.0 / diag
    ivp /= np.sum(ivp)
    return float(ivp @ sub_cov @ ivp)


def _apply_max_weight_cap(weights: np.ndarray, max_weight: float) -> np.ndarray:
    """Project non-negative unit-sum weights onto box constraint w_i <= max_weight."""
    n = len(weights)
    if max_weight * n < 1.0 - 1e-12:
        raise ValueError(
            f"Infeasible max_weight={max_weight} for n_assets={n} (need max_weight * n >= 1.0)"
        )
    w = weights.copy()
    capped = np.zeros(n, dtype=bool)
    for _ in range(n):
        over = (~capped) & (w > max_weight + 1e-12)
        if not np.any(over):
            break
        capped |= over
        w[capped] = max_weight
        remaining_mass = max(0.0, 1.0 - float(np.sum(w[capped])))
        free = ~capped
        free_sum = float(np.sum(w[free]))
        if free_sum > 1e-12:
            w[free] *= remaining_mass / free_sum
        elif np.any(free):
            w[free] = remaining_mass / float(np.sum(free))
    total = float(np.sum(w))
    if total > 0.0:
        w /= total
    return w


def compute_hrp_weights(
    cov: np.ndarray,
    linkage_method: LinkageMethod = "single",
    max_weight: float | None = None,
    shrinkage_intensity: float | None = None,
    risk_cov: np.ndarray | None = None,
) -> HRPResult:
    """Compute Hierarchical Risk Parity (Lopez de Prado 2016) weights from a covariance matrix.

    Steps:
    1. Convert covariance matrix to correlation distance ``d_ij = sqrt(0.5 * (1 - rho_ij))``.
    2. Build agglomerative hierarchical clustering tree via ``scipy.cluster.hierarchy.linkage``.
    3. Quasi-diagonalize covariance matrix using leaf seriation ordering.
    4. Recursively bisect ordered clusters, allocating risk by inverse cluster variance
       (measured via ``risk_cov`` when provided, otherwise ``cov``).
    5. Optionally project onto ``w_i <= max_weight`` while preserving ``sum(w) = 1.0``.
    """
    if linkage_method not in VALID_LINKAGE_METHODS:
        raise ValueError(f"linkage_method must be one of {VALID_LINKAGE_METHODS}")

    cov_arr = np.asarray(cov, dtype=float)
    if cov_arr.ndim != 2 or cov_arr.shape[0] != cov_arr.shape[1]:
        raise ValueError("cov must be a square 2D matrix")
    n_assets = cov_arr.shape[0]
    if n_assets == 0:
        raise ValueError("cov must have at least 1 asset")

    cov_sym = 0.5 * (cov_arr + cov_arr.T)
    np.fill_diagonal(cov_sym, np.clip(np.diag(cov_sym), 1e-12, None))

    if risk_cov is None:
        risk_sym = cov_sym
    else:
        r_arr = np.asarray(risk_cov, dtype=float)
        if r_arr.shape != cov_arr.shape:
            raise ValueError("risk_cov must match cov shape")
        risk_sym = 0.5 * (r_arr + r_arr.T)
        np.fill_diagonal(risk_sym, np.clip(np.diag(risk_sym), 1e-12, None))

    if n_assets == 1:
        return HRPResult(
            weights=np.array([1.0], dtype=float),
            ordered_indices=np.array([0], dtype=int),
            linkage_matrix=np.empty((0, 4), dtype=float),
            shrinkage_intensity=shrinkage_intensity,
        )

    corr = cov_to_corr(cov_sym)
    dist = np.sqrt(np.clip(0.5 * (1.0 - corr), 0.0, 1.0))
    np.fill_diagonal(dist, 0.0)
    dist_condensed = squareform(dist, checks=False)

    link_mat = linkage(dist_condensed, method=linkage_method)
    ordered = np.asarray(leaves_list(link_mat), dtype=int)

    weights = np.ones(n_assets, dtype=float)
    clusters: list[list[int]] = [ordered.tolist()]
    while clusters:
        next_clusters: list[list[int]] = []
        for cluster in clusters:
            if len(cluster) <= 1:
                continue
            split = len(cluster) // 2
            left = cluster[:split]
            right = cluster[split:]
            var_left = _cluster_variance(risk_sym, left)
            var_right = _cluster_variance(risk_sym, right)
            total_var = var_left + var_right
            alpha = 0.5 if total_var <= 1e-16 else 1.0 - var_left / total_var
            weights[left] *= alpha
            weights[right] *= 1.0 - alpha
            if len(left) > 1:
                next_clusters.append(left)
            if len(right) > 1:
                next_clusters.append(right)
        clusters = next_clusters

    weights = np.clip(weights, 0.0, None)
    total = float(np.sum(weights))
    weights = weights / total if total > 0.0 else np.full(n_assets, 1.0 / n_assets)

    if max_weight is not None:
        weights = _apply_max_weight_cap(weights, max_weight)

    return HRPResult(
        weights=weights,
        ordered_indices=ordered,
        linkage_matrix=link_mat,
        shrinkage_intensity=shrinkage_intensity,
    )


def hrp_allocate(
    returns: np.ndarray,
    cov_method: CovMethod = "sample",
    linkage_method: LinkageMethod = "single",
    ewma_span: int | None = None,
    max_weight: float | None = None,
    risk_measure: RiskMeasure = "variance",
) -> HRPResult:
    """Estimate covariance from ``returns`` and return Hierarchical Risk Parity weights.

    When ``risk_measure="semivariance"``, clustering still uses the full-sample
    correlation distance while recursive bisection allocates risk using an equal
    blend of full covariance and downside semi-covariance (``2 * E[r_- r_-^T]``).
    """
    if risk_measure not in VALID_RISK_MEASURES:
        raise ValueError(f"risk_measure must be one of {VALID_RISK_MEASURES}")

    cov, shrinkage = estimate_covariance(returns, method=cov_method, ewma_span=ewma_span)
    risk_cov: np.ndarray | None = None
    if risk_measure == "semivariance":
        x = np.asarray(returns, dtype=float)
        neg = np.minimum(x, 0.0)
        semi_cov = (2.0 * (neg.T @ neg)) / float(max(1, x.shape[0]))
        semi_cov = 0.5 * (semi_cov + semi_cov.T)
        risk_cov = 0.5 * cov + 0.5 * semi_cov
    return compute_hrp_weights(
        cov=cov,
        linkage_method=linkage_method,
        max_weight=max_weight,
        shrinkage_intensity=shrinkage,
        risk_cov=risk_cov,
    )
