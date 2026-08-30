"""
CLI runner for the Genetic-Programming symbolic-regression baseline.

Mirrors the SINDy runner so results line up in the experiments section.

Examples
--------
    python run_gp.py --data-root "<dataset>" --regime dense_clean
    python run_gp.py --data-root "<dataset>" --system SYS_C_LORENZ --regime dense_clean
    python run_gp.py --data-root "<dataset>" --hidden --regime dense_clean
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from data import load_group, systems_in
from gp_discover import GPConfig, discover_gp

BENCHMARK_HINTS = {
    "SYS_A_DAMPED_OSCILLATOR": "truth: dx1=x2, dx2=-x1-0.12 x2",
    "SYS_B_PREDATOR_PREY": "truth: Lotka-Volterra",
    "SYS_C_LORENZ": "truth: Lorenz (sigma=10, rho=28, beta=8/3)",
}


def cfg_from_args(args) -> GPConfig:
    fs = tuple(args.functions.split(","))
    pc = "auto" if str(args.parsimony) == "auto" else float(args.parsimony)
    return GPConfig(
        function_set=fs,
        population_size=args.population,
        generations=args.generations,
        parsimony_coefficient=pc,
        n_restarts=args.restarts,
        smooth=not args.no_smooth,
    )


def print_result(label, res):
    print(f"\n=== {label} ===")
    hint = BENCHMARK_HINTS.get(label.split(" ")[0])
    if hint:
        print(f"  [{hint}]")
    for eq in res.equations:
        print(f"  {eq.pretty()}")
        print(f"       R2={eq.r2:.4f}  complexity={eq.complexity} nodes  "
              f"(R2 across {len(eq.r2_all)} restarts: "
              f"{np.min(eq.r2_all):.3f}..{np.max(eq.r2_all):.3f})")
        stable = [f"{m}:{p:.2f}" for m, p in eq.monomial_freq.items() if p >= 0.4]
        print("       monomial recovery freq: " + ", ".join(stable[:8]))
        # reliability: high best-R2 AND a term set that recurs across restarts
        recurring = sum(1 for p in eq.monomial_freq.values() if p >= 0.8)
        if eq.r2 < 0.5:
            flag = "UNRECOVERABLE (low fit)"
        elif recurring >= 1 and np.min(eq.r2_all) >= 0.5:
            flag = "stable across restarts"
        else:
            flag = "LOW-CONFIDENCE (form varies across restarts)"
        print(f"       reliability: {flag}")


def rows_for_csv(label, regime, res):
    rows = []
    for eq in res.equations:
        rows.append({
            "system": label,
            "regime": regime,
            "target": f"d{eq.target}/dt",
            "expression": str(eq.expr),
            "r2_best": eq.r2,
            "r2_min": float(np.min(eq.r2_all)),
            "complexity_nodes": eq.complexity,
            "top_monomials": "; ".join(
                f"{m}({p:.2f})" for m, p in list(eq.monomial_freq.items())[:6]),
        })
    return rows


def main():
    ap = argparse.ArgumentParser(description="GP symbolic-regression discovery")
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--regime", default="dense_clean")
    ap.add_argument("--system", default=None)
    ap.add_argument("--hidden", action="store_true")
    ap.add_argument("--functions", default="add,sub,mul",
                    help="comma-separated gplearn function set")
    ap.add_argument("--population", type=int, default=2000)
    ap.add_argument("--generations", type=int, default=20)
    ap.add_argument("--parsimony", default="auto",
                    help="gplearn parsimony coefficient: 'auto' or a float")
    ap.add_argument("--restarts", type=int, default=5)
    ap.add_argument("--no-smooth", action="store_true")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "results"))
    args = ap.parse_args()

    train_dir = os.path.join(args.data_root, "train")
    hidden_dir = os.path.join(args.data_root, "hidden_system")
    cfg = cfg_from_args(args)
    csv_rows = []

    if args.hidden:
        trajs = load_group(hidden_dir, regime=args.regime)
        if trajs:
            print(f"\n########## HIDDEN SYSTEM (GP) — regime={args.regime} ##########")
            res = discover_gp(trajs, cfg)
            print_result("HIDDEN", res)
            csv_rows += rows_for_csv("HIDDEN", args.regime, res)
    else:
        sys_list = [args.system] if args.system else systems_in(train_dir)
        print(f"\n########## BENCHMARKS (GP) — regime={args.regime} ##########")
        for system in sys_list:
            trajs = load_group(train_dir, system=system, regime=args.regime)
            if not trajs:
                continue
            res = discover_gp(trajs, cfg)
            print_result(f"{system} (regime={args.regime})", res)
            csv_rows += rows_for_csv(system, args.regime, res)

    if csv_rows:
        os.makedirs(args.out, exist_ok=True)
        out_csv = os.path.join(args.out, "gp_equations.csv")
        pd.DataFrame(csv_rows).to_csv(out_csv, index=False)
        print(f"\nwrote {out_csv}  ({len(csv_rows)} rows)")


if __name__ == "__main__":
    main()
