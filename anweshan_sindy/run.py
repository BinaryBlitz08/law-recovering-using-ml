"""
CLI runner for the Anweshan SINDy pipeline.

Examples
--------
# Discover all benchmark systems in the dense_clean regime, validate on held-out ICs:
    python run.py --data-root "<dataset>" --regime dense_clean

# Robust run on a noisy regime with weak form + ensemble UQ:
    python run.py --data-root "<dataset>" --regime dense_noisy --weak

# Point the FINAL methodology at the hidden system (no equations expected):
    python run.py --data-root "<dataset>" --hidden --regime dense_clean

# Sweep every regime for one system and dump a CSV of coefficients + inclusion probs:
    python run.py --data-root "<dataset>" --sweep --system SYS_C_LORENZ
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from data import load_group, systems_in
from discover import DiscoveryConfig, confidence_report, discover, rollout_error

BENCHMARK_HINTS = {
    "SYS_A_DAMPED_OSCILLATOR": "expect linear damped oscillator: dx1=x2, dx2=-w^2 x1 - c x2",
    "SYS_B_PREDATOR_PREY": "expect Lotka-Volterra: dx1= a x1 - b x1 x2, dx2= -c x2 + d x1 x2",
    "SYS_C_LORENZ": "expect Lorenz: dx1=s(x2-x1), dx2=x1(r-x3)-x2, dx3=x1 x2 - b x3",
}


def cfg_from_args(args) -> DiscoveryConfig:
    return DiscoveryConfig(
        poly_degree=args.degree,
        threshold=args.threshold,
        alpha=args.alpha,
        ensemble=not args.no_ensemble,
        n_models=args.n_models,
        smoothed=not args.no_smooth,
        weak=args.weak,
    )


def print_result(system, res, val_metrics=None):
    print(f"\n=== {system} ===")
    hint = BENCHMARK_HINTS.get(system)
    if hint:
        print(f"  [{hint}]")
    print(res.report())
    if res.inclusion_prob is not None:
        print("  per-term inclusion probability (ensemble):")
        for ti, name in enumerate(res.input_names):
            probs = res.inclusion_prob[ti]
            terms = [
                f"{res.feature_names[fi]}:{probs[fi]:.2f}"
                for fi in np.argsort(-probs)
                if probs[fi] > 0.1
            ]
            print(f"    d{name}/dt <- " + ", ".join(terms))
        low = np.mean((res.inclusion_prob > 0.1) & (res.inclusion_prob < 0.9))
        flag = "LOW-CONFIDENCE terms present" if low > 0 else "all active terms stable"
        print(f"  reliability flag: {flag}")
        # Distilled model: keep only terms the ensemble includes >=90% of the time.
        print("  distilled model (inclusion_prob >= 0.9):")
        for ti, name in enumerate(res.input_names):
            keep = res.inclusion_prob[ti] >= 0.9
            terms = [
                f"{res.coef[ti, fi]:+.4g} {res.feature_names[fi]}"
                for fi in range(len(res.feature_names)) if keep[fi]
            ]
            rhs = " ".join(terms) if terms else "0  (nothing confidently recovered)"
            print(f"    d{name}/dt = {rhs}")
    if val_metrics:
        m = val_metrics
        print(f"  validation: one-step RMSE={m['one_step_rmse']:.4g}  "
              f"rollout RMSE={m['rollout_rmse']:.4g}")


def rows_for_csv(system, regime, res):
    rows = []
    for ti, name in enumerate(res.input_names):
        for fi, fname in enumerate(res.feature_names):
            c = res.coef[ti, fi]
            if abs(c) < 1e-9 and (res.inclusion_prob is None or res.inclusion_prob[ti, fi] < 0.1):
                continue
            rows.append({
                "system": system,
                "regime": regime,
                "target": f"d{name}/dt",
                "term": fname,
                "coef": c,
                "coef_std": None if res.coef_std is None else res.coef_std[ti, fi],
                "inclusion_prob": None if res.inclusion_prob is None else res.inclusion_prob[ti, fi],
            })
    return rows


TIER_MARK = {"CONFIDENT": "[++]", "NON-IDENTIFIABLE": "[~?]", "UNRECOVERABLE": "[XX]"}


def print_confidence(label, reports):
    print(f"\n=== {label} — confidence report ===")
    for r in reports:
        deg_r2 = "  ".join(f"deg{d}:R2={v:.3f}" for d, v in r.r2.items())
        print(f"  {TIER_MARK.get(r.tier, '[..]')} d{r.target}/dt  {r.tier}")
        print(f"       {deg_r2}")
        print(f"       {r.detail}")
        if r.tier == "UNRECOVERABLE":
            print(f"       -> reported as: d{r.target}/dt = <flagged: not recovered>")
        else:
            print(f"       -> parsimonious form: d{r.target}/dt = {r.equation}")
    order = ["CONFIDENT", "NON-IDENTIFIABLE", "UNRECOVERABLE"]
    counts = {t: sum(1 for r in reports if r.tier == t) for t in order}
    print("  summary: " + ", ".join(f"{counts[t]} {t.lower()}" for t in order))


def run_confidence(args, cfg, dirs):
    train_dir, val_dir, hidden_dir = dirs
    degrees = tuple(int(d) for d in args.degrees.split(","))
    if args.hidden:
        trajs = load_group(hidden_dir, regime=args.regime)
        if trajs:
            reports, _ = confidence_report(trajs, degrees=degrees, base_cfg=cfg)
            print_confidence(f"HIDDEN (regime={args.regime})", reports)
        return
    sys_list = [args.system] if args.system else systems_in(train_dir)
    for system in sys_list:
        trajs = load_group(train_dir, system=system, regime=args.regime)
        if not trajs:
            continue
        reports, _ = confidence_report(trajs, degrees=degrees, base_cfg=cfg)
        print_confidence(f"{system} (regime={args.regime})", reports)


def main():
    ap = argparse.ArgumentParser(description="Anweshan SINDy discovery pipeline")
    ap.add_argument("--data-root", required=True,
                    help="dataset root containing train/ validation/ hidden_system/")
    ap.add_argument("--regime", default="dense_clean")
    ap.add_argument("--system", default=None, help="restrict to one system")
    ap.add_argument("--hidden", action="store_true", help="run on hidden_system/")
    ap.add_argument("--sweep", action="store_true",
                    help="run every regime and write results/coefficients.csv")
    ap.add_argument("--degree", type=int, default=2)
    ap.add_argument("--threshold", type=float, default=0.02)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--n-models", type=int, default=100)
    ap.add_argument("--no-ensemble", action="store_true")
    ap.add_argument("--no-smooth", action="store_true")
    ap.add_argument("--weak", action="store_true")
    ap.add_argument("--report-confidence", action="store_true",
                    help="fit across degrees, tier each equation CONFIDENT / "
                         "NON-IDENTIFIABLE / UNRECOVERABLE")
    ap.add_argument("--degrees", default="2,3",
                    help="comma-separated degrees for --report-confidence")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "results"))
    args = ap.parse_args()

    train_dir = os.path.join(args.data_root, "train")
    val_dir = os.path.join(args.data_root, "validation")
    hidden_dir = os.path.join(args.data_root, "hidden_system")

    if args.report_confidence:
        run_confidence(args, cfg_from_args(args), (train_dir, val_dir, hidden_dir))
        return

    all_regimes = ["dense_clean", "sparse_clean", "dense_noisy",
                   "sparse_noisy", "irregular_noisy", "partial_noisy"]
    regimes = all_regimes if args.sweep else [args.regime]

    csv_rows = []

    if args.hidden:
        for regime in regimes:
            trajs = load_group(hidden_dir, regime=regime)
            if not trajs:
                continue
            print(f"\n########## HIDDEN SYSTEM — regime={regime} ##########")
            res = discover(trajs, cfg_from_args(args))
            print_result("HIDDEN", res)
            csv_rows += rows_for_csv("HIDDEN", regime, res)
    else:
        for regime in regimes:
            src = train_dir
            sys_list = ([args.system] if args.system
                        else systems_in(src))
            print(f"\n########## BENCHMARKS — regime={regime} ##########")
            for system in sys_list:
                train = load_group(src, system=system, regime=regime)
                if not train:
                    continue
                res = discover(train, cfg_from_args(args))
                # validate on held-out ICs (same system, same regime)
                val = load_group(val_dir, system=system, regime=regime)
                vm = rollout_error(res, val[0]) if val else None
                print_result(system, res, vm)
                csv_rows += rows_for_csv(system, regime, res)

    if csv_rows:
        os.makedirs(args.out, exist_ok=True)
        out_csv = os.path.join(args.out, "coefficients.csv")
        pd.DataFrame(csv_rows).to_csv(out_csv, index=False)
        print(f"\nwrote {out_csv}  ({len(csv_rows)} rows)")


if __name__ == "__main__":
    main()
