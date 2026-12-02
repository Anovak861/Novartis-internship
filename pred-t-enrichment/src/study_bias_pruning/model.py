"""Degree-projection model.

Learns ``log1p(degree) ~ features`` on the training network (P. falciparum) and
projects an *expected* degree for any protein given the same features. The
projection is the "bias-free" reference: a node whose observed degree greatly
exceeds its projection is a candidate over-studied hub.

Backend: prefers XGBoost when installed, otherwise falls back to scikit-learn's
``HistGradientBoostingRegressor`` (same gradient-boosted-trees family). Both are
driven by the shared :class:`config.ModelConfig`, so results are comparable and
the pipeline runs on the offline box where xgboost is absent.
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from . import config


def _has_xgboost() -> bool:
    try:
        import xgboost  # noqa: F401
        return True
    except Exception:
        return False


@dataclass
class DegreeModel:
    """Fitted degree-projection regressor + its metadata."""

    estimator: Any
    backend: str
    feature_columns: tuple[str, ...]
    cfg: config.ModelConfig

    # -- prediction -------------------------------------------------------- #
    def predict_log_degree(self, X: pd.DataFrame) -> np.ndarray:
        Xv = X[list(self.feature_columns)].to_numpy(dtype=float)
        return np.asarray(self.estimator.predict(Xv), dtype=float)

    def predict_degree(self, X: pd.DataFrame) -> np.ndarray:
        """Projected degree on the natural (non-log) scale, clipped at >= 0."""
        return np.clip(np.expm1(self.predict_log_degree(X)), 0.0, None)

    def feature_importance(self, table: pd.DataFrame | None = None,
                           *, n_repeats: int = 10,
                           random_state: int = 0) -> pd.Series:
        """Feature importances, higher == more influential on projected degree.

        XGBoost exposes native gain-based importances. ``HistGradientBoostingRegressor``
        does not, so when ``table`` (with the training target) is supplied we
        compute permutation importance on it; without it we fall back to zeros.
        """
        est = self.estimator
        imp = getattr(est, "feature_importances_", None)
        if imp is None:
            if table is not None:
                from sklearn.inspection import permutation_importance

                X = table[list(self.feature_columns)].to_numpy(dtype=float)
                y = table[config.TRAIN_TARGET].to_numpy(dtype=float)
                r = permutation_importance(
                    est, X, y, n_repeats=n_repeats, random_state=random_state,
                    scoring="r2",
                )
                imp = r.importances_mean
            else:
                imp = np.zeros(len(self.feature_columns))
        return pd.Series(np.asarray(imp, dtype=float),
                         index=list(self.feature_columns),
                         name="importance").sort_values(ascending=False)

    # -- persistence ------------------------------------------------------- #
    def save(self, path: str) -> None:
        with open(path, "wb") as fh:
            pickle.dump(self, fh)

    @staticmethod
    def load(path: str) -> "DegreeModel":
        with open(path, "rb") as fh:
            return pickle.load(fh)


@dataclass
class DegreeCalibrator:
    """Percentile-indexed additive (log-space) correction of projected degree.

    Gradient-boosted regressors trained on ``log1p(degree)`` shrink their
    predictions toward the mean, so they systematically *under-project* the
    degree of high-degree hubs (visible as a downward-curving residual at the
    top of the projection in the diagnostics). :class:`DegreeCalibrator` learns,
    on the training network, the median residual ``log1p(actual) -
    log1p(projected)`` as a function of the *percentile* of the projected
    degree, then adds that shift back. Because the correction is keyed to the
    projected-degree percentile rather than to raw degrees, the **same** map
    transfers to another network's projections (e.g. applying the
    P. falciparum-learned hub correction when projecting onto the human
    network).
    """

    proj_sorted: np.ndarray        # sorted training log1p(projected) degrees
    percentile_grid: np.ndarray    # bin-centre percentiles in [0, 1]
    delta_grid: np.ndarray         # median log-space residual per percentile bin

    @staticmethod
    def fit(projected: np.ndarray, actual: np.ndarray, *,
            n_bins: int = 20) -> "DegreeCalibrator":
        p = np.asarray(projected, dtype=float)
        a = np.asarray(actual, dtype=float)
        lp, la = np.log1p(p), np.log1p(a)
        order = np.argsort(lp, kind="stable")
        lp_s = lp[order]
        resid_s = (la - lp)[order]
        n = lp_s.size
        q = (np.arange(n) + 0.5) / n              # percentile of each node
        edges = np.linspace(0.0, 1.0, n_bins + 1)
        centres, deltas = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (q >= lo) & ((q < hi) if hi < 1.0 else (q <= hi))
            if m.any():
                centres.append(0.5 * (lo + hi))
                deltas.append(float(np.median(resid_s[m])))
        return DegreeCalibrator(
            proj_sorted=lp_s,
            percentile_grid=np.asarray(centres, dtype=float),
            delta_grid=np.asarray(deltas, dtype=float),
        )

    def _percentile(self, lp: np.ndarray) -> np.ndarray:
        n = self.proj_sorted.size
        ranks = (np.arange(n) + 0.5) / n
        return np.interp(lp, self.proj_sorted, ranks,
                         left=ranks[0], right=ranks[-1])

    def shift(self, projected: np.ndarray) -> np.ndarray:
        """Additive log-space correction for each projected degree."""
        lp = np.log1p(np.asarray(projected, dtype=float))
        q = self._percentile(lp)
        return np.interp(q, self.percentile_grid, self.delta_grid,
                         left=self.delta_grid[0], right=self.delta_grid[-1])

    def transform(self, projected: np.ndarray) -> np.ndarray:
        """Calibrated projected degree on the natural scale (clipped >= 0)."""
        lp = np.log1p(np.asarray(projected, dtype=float))
        return np.clip(np.expm1(lp + self.shift(projected)), 0.0, None)


@dataclass
class CalibratedDegreeModel:
    """A :class:`DegreeModel` whose projections pass through a percentile shift.

    Quacks like :class:`DegreeModel` for the pruning code (which only needs
    ``feature_columns`` and ``predict_degree`` / ``predict_log_degree``).
    """

    base: DegreeModel
    calibrator: DegreeCalibrator

    @property
    def feature_columns(self) -> tuple[str, ...]:
        return self.base.feature_columns

    def predict_degree(self, X: pd.DataFrame) -> np.ndarray:
        return self.calibrator.transform(self.base.predict_degree(X))

    def predict_log_degree(self, X: pd.DataFrame) -> np.ndarray:
        return np.log1p(self.predict_degree(X))


def _build_estimator(cfg: config.ModelConfig):
    if _has_xgboost():
        import xgboost as xgb

        est = xgb.XGBRegressor(
            n_estimators=cfg.n_estimators,
            learning_rate=cfg.learning_rate,
            max_depth=cfg.max_depth,
            subsample=cfg.subsample,
            colsample_bytree=cfg.colsample_bytree,
            min_child_weight=cfg.min_child_samples,
            reg_lambda=cfg.reg_lambda,
            reg_alpha=cfg.reg_alpha,
            gamma=cfg.gamma,
            random_state=cfg.random_state,
            objective="reg:squarederror",
            n_jobs=-1,
        )
        return est, "xgboost"

    from sklearn.ensemble import HistGradientBoostingRegressor

    est = HistGradientBoostingRegressor(
        max_iter=cfg.n_estimators,
        learning_rate=cfg.learning_rate,
        max_depth=cfg.max_depth,
        min_samples_leaf=cfg.min_child_samples,
        random_state=cfg.random_state,
        early_stopping=True,
        validation_fraction=cfg.validation_fraction,
    )
    return est, "sklearn_hgbr"


def train_degree_model(
    table: pd.DataFrame,
    cfg: config.ModelConfig | None = None,
    *,
    feature_columns: tuple[str, ...] = config.FEATURE_COLUMNS,
) -> DegreeModel:
    """Fit the degree-projection model on an assembled feature table.

    ``table`` must contain ``feature_columns`` plus the ``log1p_degree`` target
    (see :func:`features.assemble_feature_table`).
    """
    cfg = cfg or config.ModelConfig()
    X = table[list(feature_columns)].to_numpy(dtype=float)
    y = table[config.TRAIN_TARGET].to_numpy(dtype=float)
    est, backend = _build_estimator(cfg)
    est.fit(X, y)
    return DegreeModel(estimator=est, backend=backend,
                       feature_columns=tuple(feature_columns), cfg=cfg)


def train_with_holdout_diagnostics(
    table: pd.DataFrame,
    cfg: config.ModelConfig | None = None,
    *,
    feature_columns: tuple[str, ...] = config.FEATURE_COLUMNS,
    test_fraction: float | None = None,
    random_state: int | None = None,
) -> tuple[DegreeModel, dict[str, object]]:
    """Fit with a held-out test split for honest diagnostics, then refit on all.

    A ``test_fraction`` slice of ``table`` is held out; a *diagnostic* model is
    trained on the remainder and scored on the held-out rows (this is the number
    to trust for how well degree is projected out-of-sample). The **returned
    model is then refit on 100 % of ``table``** — we only ever ship the
    all-data model, per the experiment design; the split exists purely to
    report generalisation.

    Returns ``(final_model, diagnostics)`` where ``diagnostics`` carries
    ``holdout`` (out-of-sample metrics), ``train_split`` (in-sample on the
    diagnostic train rows), ``in_sample_full`` (final model on all rows), and
    the split sizes.
    """
    cfg = cfg or config.ModelConfig()
    if test_fraction is None:
        test_fraction = cfg.holdout_test_fraction
    if random_state is None:
        random_state = cfg.random_state

    n = len(table)
    diagnostics: dict[str, object] = {"test_fraction": float(test_fraction)}

    if 0.0 < test_fraction < 1.0 and n >= 10:
        from sklearn.model_selection import train_test_split

        idx = np.arange(n)
        train_idx, test_idx = train_test_split(
            idx, test_size=test_fraction, random_state=random_state
        )
        train_tbl = table.iloc[train_idx]
        test_tbl = table.iloc[test_idx]
        diag_model = train_degree_model(train_tbl, cfg, feature_columns=feature_columns)
        diagnostics["holdout"] = evaluate_fit(diag_model, test_tbl)
        diagnostics["train_split"] = evaluate_fit(diag_model, train_tbl)
        diagnostics["n_train"] = int(len(train_idx))
        diagnostics["n_test"] = int(len(test_idx))
    else:
        diagnostics["holdout"] = None
        diagnostics["note"] = (
            "holdout skipped (test_fraction outside (0,1) or fewer than 10 rows)"
        )

    # Ship the all-data model regardless of the split above.
    final = train_degree_model(table, cfg, feature_columns=feature_columns)
    diagnostics["in_sample_full"] = evaluate_fit(final, table)
    diagnostics["trained_on_all_data"] = True
    return final, diagnostics


def evaluate_fit(model: DegreeModel, table: pd.DataFrame) -> dict[str, float]:
    """In-sample fit diagnostics (Spearman/Pearson on log-degree, RMSE)."""
    from scipy.stats import pearsonr, spearmanr

    y = table[config.TRAIN_TARGET].to_numpy(dtype=float)
    yhat = model.predict_log_degree(table)
    rmse = float(np.sqrt(np.mean((y - yhat) ** 2)))
    return {
        "n": int(len(y)),
        "rmse_log_degree": rmse,
        "pearson_log_degree": float(pearsonr(y, yhat)[0]) if len(y) > 2 else float("nan"),
        "spearman_log_degree": float(spearmanr(y, yhat)[0]) if len(y) > 2 else float("nan"),
    }
