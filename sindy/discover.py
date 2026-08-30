"""
SINDy-based governing-equation discovery with ensemble uncertainty.

Core method:  Brunton, Proctor & Kutz, PNAS 2016 (SINDy).
Robustness:   SmoothedFiniteDifference for noisy/irregular data; optional weak form.
Uncertainty:  EnsembleOptimizer (bagging) -> per-coefficient inclusion probability,
              which is exactly what "flag unreliable discovery" / coverage need.
              cf. Fasel, Kutz, Brunton & Proctor, Ensemble-SINDy, Proc. R. Soc. A 2022.

The design goal is one methodology that runs unchanged across every regime and on
the hidden system — per the evaluation protocol, no bespoke per-system model.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import pysindy as ps

from data import Trajectory, is_uniform


@dataclass
class DiscoveryConfig:
    poly_degree: int = 2
    threshold: float = 0.02          # STLSQ sparsity threshold (raw coefficient scale)
    alpha: float = 0.05              # ridge regularization
    ensemble: bool = True
    n_models: int = 100
    subset_frac: float = 0.6         # fraction of rows per bagged model
    smoothed: bool = True            # SmoothedFiniteDifference (robust to noise)
    weak: bool = False               # weak-form library (dense/uniform grids only)
    normalize_columns: bool = False  # inflates large-magnitude columns; keep off by default
    inclusion_tol: float = 1e-6      # |coef| above this counts as "included"


@dataclass
class DiscoveryResult:
    equations: list[str]
    feature_names: list[str]
    input_names: list[str]
    coef: np.ndarray                       # (n_targets, n_features) point estimate
    inclusion_prob: np.ndarray | None      # (n_targets, n_features) or None
    coef_std: np.ndarray | None            # ensemble std or None
    complexity: int                        # number of active terms
    model: ps.SINDy = field(repr=False, default=None)

    def report(self) -> str:
        lines = []
        for name, eq in zip(self.input_names, self.equations):
            lines.append(f"  d{name}/dt = {eq}")
        lines.append(f"  complexity (active terms): {self.complexity}")
        return "\n".join(lines)


def _make_optimizer(cfg: DiscoveryConfig):
    base = ps.STLSQ(threshold=cfg.threshold, alpha=cfg.alpha,
                    normalize_columns=cfg.normalize_columns)
    if not cfg.ensemble:
        return base
    return ps.EnsembleOptimizer(
        opt=base,
        bagging=True,
        n_models=cfg.n_models,
        n_subset=None,          # set per-fit below via replace/subset frac handled by lib
        replace=True,
    )


def _library(cfg: DiscoveryConfig, t: np.ndarray, n_states: int):
    if cfg.weak and is_uniform(t):
        # Temporal weak form: integrate against test functions -> avoids differentiating
        # noisy data. Only well-posed on (near) uniform grids, hence the guard.
        return ps.WeakPDELibrary(
            function_library=ps.PolynomialLibrary(degree=cfg.poly_degree, include_bias=True),
            derivative_order=0,
            spatiotemporal_grid=t,
            is_uniform=True,
            K=min(200, max(20, len(t) // 3)),
        )
    return ps.PolynomialLibrary(degree=cfg.poly_degree, include_bias=True)


def discover(trajs: list[Trajectory], cfg: DiscoveryConfig | None = None) -> DiscoveryResult:
    """Fit one SINDy model to one or more trajectories of the SAME system."""
    cfg = cfg or DiscoveryConfig()
    if not trajs:
        raise ValueError("no trajectories given")

    input_names = trajs[0].feature_names
    n_states = trajs[0].n_states

    # Differentiation: smoothed finite difference tolerates noise; the library still
    # sees the (possibly irregular) t array so non-uniform sampling is handled.
    if cfg.smoothed and not cfg.weak:
        diff = ps.SmoothedFiniteDifference()
    else:
        diff = ps.FiniteDifference()

    lib = _library(cfg, trajs[0].t, n_states)
    opt = _make_optimizer(cfg)

    model = ps.SINDy(
        feature_library=lib,
        optimizer=opt,
        differentiation_method=diff,
    )

    x_list = [tr.X for tr in trajs]
    t_list = [tr.t for tr in trajs]
    multiple = len(trajs) > 1

    if multiple:
        model.fit(x_list, t=t_list, feature_names=input_names)
    else:
        model.fit(x_list[0], t=t_list[0], feature_names=input_names)

    coef = np.asarray(model.coefficients())
    feat_names = model.get_feature_names()

    inclusion_prob = None
    coef_std = None
    if cfg.ensemble and hasattr(opt, "coef_list") and opt.coef_list is not None:
        stack = np.asarray(opt.coef_list)          # (n_models, n_targets, n_features)
        inclusion_prob = np.mean(np.abs(stack) > cfg.inclusion_tol, axis=0)
        coef_std = np.std(stack, axis=0)

    equations = model.equations(precision=4)
    complexity = int(np.count_nonzero(coef))

    return DiscoveryResult(
        equations=equations,
        feature_names=feat_names,
        input_names=input_names,
        coef=coef,
        inclusion_prob=inclusion_prob,
        coef_std=coef_std,
        complexity=complexity,
        model=model,
    )


def derivative_r2(model: ps.SINDy, trajs: list[Trajectory]) -> np.ndarray:
    """Per-target R^2 of the discovered RHS against numerically estimated derivatives."""
    fd = model.differentiation_method
    X = np.vstack([tr.X for tr in trajs])
    D = np.vstack([fd(tr.X, tr.t) for tr in trajs])
    pred = model.predict(X)
    n = min(len(D), len(pred))
    D, pred = D[:n], pred[:n]
    r2 = []
    for i in range(D.shape[1]):
        yt, yp = D[:, i], pred[:, i]
        ss_res = np.sum((yt - yp) ** 2)
        ss_tot = np.sum((yt - yt.mean()) ** 2)
        r2.append(1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan)
    return np.array(r2)


@dataclass
class EqConfidence:
    target: str
    r2: dict                 # {degree: R^2}
    supports: dict           # {degree: frozenset of active feature names}
    tier: str                # CONFIDENT | NON-IDENTIFIABLE | UNRECOVERABLE
    detail: str
    equation: str            # parsimonious (lowest-degree) recovered RHS


def confidence_report(
    trajs: list[Trajectory],
    degrees: tuple[int, ...] = (2, 3),
    base_cfg: DiscoveryConfig | None = None,
    r2_floor: float = 0.5,
    rel_support_tol: float = 0.02,
) -> tuple[list[EqConfidence], dict]:
    """Fit across polynomial degrees and assign a per-equation confidence tier.

    CONFIDENT       : R^2 >= floor at every degree AND identical active support
                      (the recovered form does not change when the library grows).
    NON-IDENTIFIABLE: strong fit (R^2 >= floor) but the support changes with degree
                      -> the numerical derivative is explained, but the symbolic form
                      is not unique (typically collinear near-constant features).
    UNRECOVERABLE   : R^2 < floor at every degree -> no polynomial in the observed
                      states explains this state's dynamics; flag, do not guess.
    """
    cfg0 = base_cfg or DiscoveryConfig()
    input_names = trajs[0].feature_names
    fits = {}
    for d in degrees:
        res = discover(trajs, replace(cfg0, poly_degree=d))
        fits[d] = (res, derivative_r2(res.model, trajs))

    lo = min(degrees)
    lo_res = fits[lo][0]
    reports = []
    for ti, name in enumerate(input_names):
        r2map = {d: float(fits[d][1][ti]) for d in degrees}
        # "Significant" support: terms whose magnitude is a meaningful fraction of the
        # largest coefficient in that equation. This ignores tiny spurious terms so a
        # negligible junk coefficient does not spuriously flip the stability verdict.
        supports = {}
        for d in degrees:
            res = fits[d][0]
            row = np.abs(res.coef[ti])
            cutoff = max(cfg0.inclusion_tol, rel_support_tol * row.max())
            supports[d] = frozenset(
                fname for fi, fname in enumerate(res.feature_names)
                if row[fi] > cutoff
            )
        r2min, r2max = min(r2map.values()), max(r2map.values())
        stable = all(supports[d] == supports[lo] for d in degrees)

        if r2max < r2_floor:
            tier = "UNRECOVERABLE"
            detail = (f"R^2<{r2_floor} at every degree (max {r2max:.2f}); "
                      f"no polynomial in observed states explains it")
        elif stable and r2min >= r2_floor:
            tier = "CONFIDENT"
            detail = (f"identical support across degrees {list(degrees)}, "
                      f"R^2 in [{r2min:.3f}, {r2max:.3f}]")
        else:
            changed = sorted(supports[max(degrees)] - supports[lo])
            tier = "NON-IDENTIFIABLE"
            detail = (f"strong fit (R^2 {r2min:.3f}-{r2max:.3f}) but support changes "
                      f"with degree (adds {changed or 'terms'}); form not unique")

        reports.append(EqConfidence(
            target=name,
            r2=r2map,
            supports={d: set(s) for d, s in supports.items()},
            tier=tier,
            detail=detail,
            equation=lo_res.equations[ti],
        ))
    return reports, fits


def rollout_error(result: DiscoveryResult, traj: Trajectory) -> dict:
    """One-step and rollout RMSE of the discovered model on a held-out trajectory."""
    model = result.model
    out = {"one_step_rmse": np.nan, "rollout_rmse": np.nan}
    try:
        # differentiation_method is a callable object in pysindy 2.x (no model.differentiate).
        xdot_true = model.differentiation_method(traj.X, traj.t)
        xdot_pred = model.predict(traj.X)
        n = min(len(xdot_true), len(xdot_pred))
        out["one_step_rmse"] = float(
            np.sqrt(np.mean((xdot_true[:n] - xdot_pred[:n]) ** 2))
        )
    except Exception:
        pass
    try:
        sim = model.simulate(traj.X[0], t=traj.t)
        n = min(len(sim), len(traj.X))
        out["rollout_rmse"] = float(np.sqrt(np.mean((sim[:n] - traj.X[:n]) ** 2)))
    except Exception:
        pass
    return out
