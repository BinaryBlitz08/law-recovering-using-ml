"""
Full evaluation-protocol metrics for SINDy across every system and regime.

Computes, per (system, regime):
  1. one-step derivative RMSE, rollout RMSE (on held-out validation IC)
  2. complexity (# active terms)
  3. support recovery: precision / recall / exact-match vs known true equations
  4. (robustness = the same metrics tabulated across all regimes)
  5. UQ calibration: mean ensemble inclusion prob of TRUE vs SPURIOUS terms
  6. reliability flag (any active term with 0.1 < inclusion prob < 0.9)

Writes results/metrics_sindy.csv and prints a compact table.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from data import load_group, systems_in
from discover import DiscoveryConfig, discover, rollout_error

# True active supports (feature names as emitted by PolynomialLibrary degree 2).
TRUE_SUPPORT = {
    "SYS_A_DAMPED_OSCILLATOR": {"x1": {"x2"}, "x2": {"x1", "x2"}},
    "SYS_B_PREDATOR_PREY": {"x1": {"x1", "x1 x2"}, "x2": {"x2", "x1 x2"}},
    "SYS_C_LORENZ": {"x1": {"x1", "x2"},
                     "x2": {"x1", "x2", "x1 x3"},
                     "x3": {"x3", "x1 x2"}},
}
REGIMES = ["dense_clean", "sparse_clean", "dense_noisy",
           "sparse_noisy", "irregular_noisy", "partial_noisy"]


def significant_support(res, ti, rel_tol=0.02):
    row = np.abs(res.coef[ti])
    cut = max(1e-9, rel_tol * row.max())
    return {res.feature_names[fi] for fi in range(len(res.feature_names)) if row[fi] > cut}


def support_scores(res, true_map):
    """precision, recall, exact-match fraction averaged over the system's equations."""
    precs, recs, exacts = [], [], []
    for ti, name in enumerate(res.input_names):
        got = significant_support(res, ti)
        true = true_map[name]
        tp = len(got & true)
        precs.append(tp / len(got) if got else 0.0)
        recs.append(tp / len(true) if true else 1.0)
        exacts.append(1.0 if got == true else 0.0)
    return np.mean(precs), np.mean(recs), np.mean(exacts)


def uq_calibration(res, true_map):
    """Mean inclusion prob over TRUE terms vs over SPURIOUS active terms."""
    if res.inclusion_prob is None:
        return np.nan, np.nan
    true_probs, spur_probs = [], []
    for ti, name in enumerate(res.input_names):
        true = true_map[name] if true_map else set()
        for fi, fname in enumerate(res.feature_names):
            p = res.inclusion_prob[ti, fi]
            if p <= 0.01:
                continue
            (true_probs if fname in true else spur_probs).append(p)
    return (float(np.mean(true_probs)) if true_probs else np.nan,
            float(np.mean(spur_probs)) if spur_probs else np.nan)


def reliability_flag(res):
    if res.inclusion_prob is None:
        return "n/a"
    low = np.any((res.inclusion_prob > 0.1) & (res.inclusion_prob < 0.9))
    return "LOW-CONF" if low else "stable"


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--n-models", type=int, default=60)
    args = ap.parse_args()

    train_dir = os.path.join(args.data_root, "train")
    val_dir = os.path.join(args.data_root, "validation")
    cfg = DiscoveryConfig(n_models=args.n_models)

    rows = []
    for system in systems_in(train_dir):
        true_map = TRUE_SUPPORT.get(system)
        for regime in REGIMES:
            train = load_group(train_dir, system=system, regime=regime)
            if not train:
                continue
            res = discover(train, cfg)
            val = load_group(val_dir, system=system, regime=regime)
            vm = rollout_error(res, val[0]) if val else {"one_step_rmse": np.nan,
                                                          "rollout_rmse": np.nan}
            prec = rec = exact = np.nan
            if true_map:
                prec, rec, exact = support_scores(res, true_map)
            tp, sp = uq_calibration(res, true_map)
            rows.append({
                "system": system, "regime": regime,
                "one_step_rmse": vm["one_step_rmse"],
                "rollout_rmse": vm["rollout_rmse"],
                "complexity": res.complexity,
                "support_recall": rec,
                "support_precision": prec,
                "exact_match": exact,
                "incl_true": tp, "incl_spurious": sp,
                "reliability": reliability_flag(res),
            })
            print(f"{system:26s} {regime:16s} "
                  f"rollout={vm['rollout_rmse']:.3g}  cx={res.complexity:2d}  "
                  f"recall={rec if np.isnan(rec) else round(rec,2)}  "
                  f"exact={exact if np.isnan(exact) else round(exact,2)}  "
                  f"incl(T/F)={_f(tp)}/{_f(sp)}  {reliability_flag(res)}")

    out = os.path.join(os.path.dirname(__file__), "results", "metrics_sindy.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nwrote {out}")


def _f(x):
    return "na" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.2f}"


if __name__ == "__main__":
    main()
