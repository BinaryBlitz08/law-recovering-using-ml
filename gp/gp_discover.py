"""
Genetic-Programming symbolic regression for governing-equation discovery.

Method family (contrast to SINDy's sparse regression over a *fixed* library):
free-form search over expression trees, so the functional form itself is discovered.

Key references
--------------
- Schmidt & Lipson, "Distilling Free-Form Natural Laws from Experimental Data,"
  Science 324 (2009).  The seminal GP approach to discovering dynamical laws.
- Koza, "Genetic Programming: On the Programming of Computers by Means of Natural
  Selection," MIT Press (1992).  Foundational GP.
- Cranmer, "Interpretable Machine Learning for Science with PySR and
  SymbolicRegression.jl," arXiv:2305.01582 (2023).  Modern high-performance GP-SR.
- La Cava et al., "Contemporary Symbolic Regression Methods and their Relative
  Performance" (SRBench), NeurIPS 2021.  Benchmarking context.

Implementation: gplearn (pure-Python, sklearn-style GP). We fit one regressor per
state variable to dx_i/dt = f(x1..xd), exactly paralleling the SINDy target so the
two methods are directly comparable on the same derivative estimates.

Uncertainty analog: across N random restarts we record how often each monomial
survives in the simplified expression -> a "monomial recovery frequency" that plays
the role SINDy's ensemble inclusion probability plays (flag unreliable discovery).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import sympy as sp
from scipy.signal import savgol_filter

from data import Trajectory, is_uniform

# gplearn's default variable names are X0, X1, ...  We map them to x1, x2, ...
_SYMPY_FUNCS = {
    "add": lambda a, b: a + b,
    "sub": lambda a, b: a - b,
    "mul": lambda a, b: a * b,
    "div": lambda a, b: a / b,       # display only; gplearn uses a protected div
    "neg": lambda a: -a,
    "inv": lambda a: 1 / a,
    "sqrt": sp.sqrt,
    "log": sp.log,
    "abs": sp.Abs,
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
}


@dataclass
class GPConfig:
    function_set: tuple = ("add", "sub", "mul")
    population_size: int = 2000
    generations: int = 20
    # Gentle bloat penalty interpreted on the standardized target (error is O(1) for
    # every system), so it discourages bloat without blocking legitimate multi-term
    # equations. 'auto' over-penalizes here; large fixed values collapse hard equations.
    parsimony_coefficient: object = 0.005
    n_restarts: int = 5                   # independent seeds for the UQ analog
    p_crossover: float = 0.7
    p_subtree_mutation: float = 0.1
    p_hoist_mutation: float = 0.05
    p_point_mutation: float = 0.1
    max_samples: float = 1.0
    const_range: tuple = (-5.0, 5.0)
    smooth: bool = True                   # Savitzky-Golay derivative smoothing
    round_coeffs: int = 3


@dataclass
class GPEquation:
    target: str                # x1, x2, ...
    expr: sp.Expr              # discovered RHS as a sympy expression (best restart)
    r2: float                  # derivative-fit R^2 of the best restart
    complexity: int            # node count of the best program
    monomial_freq: dict        # {monomial_str: fraction of restarts it appeared in}
    r2_all: list               # R^2 of every restart (spread = reliability)

    def pretty(self) -> str:
        return f"d{self.target}/dt = {self.expr}"


@dataclass
class GPResult:
    equations: list[GPEquation]
    input_names: list[str]

    def report(self) -> str:
        lines = []
        for eq in self.equations:
            lines.append("  " + eq.pretty())
        return "\n".join(lines)


def estimate_derivatives(X: np.ndarray, t: np.ndarray, smooth: bool = True) -> np.ndarray:
    """Numerically estimate dX/dt. Savitzky-Golay on uniform grids, else np.gradient."""
    n, d = X.shape
    if smooth and is_uniform(t) and n >= 7:
        dt = float(np.median(np.diff(t)))
        win = min(11, n if n % 2 == 1 else n - 1)
        win = max(5, win if win % 2 == 1 else win - 1)
        poly = min(3, win - 1)
        return np.column_stack([
            savgol_filter(X[:, j], window_length=win, polyorder=poly, deriv=1, delta=dt)
            for j in range(d)
        ])
    # irregular / short: variable-spacing central differences
    return np.column_stack([np.gradient(X[:, j], t) for j in range(d)])


def _stack(trajs: list[Trajectory], smooth: bool):
    X = np.vstack([tr.X for tr in trajs])
    D = np.vstack([estimate_derivatives(tr.X, tr.t, smooth) for tr in trajs])
    return X, D


def to_sympy(program, feature_names: list[str], round_coeffs: int,
             scale: float = 1.0) -> sp.Expr:
    """Convert a gplearn program to a simplified sympy expression in x1..xd names.

    `scale` multiplies the expression (used to undo target standardization)."""
    syms = {f"X{i}": sp.Symbol(name) for i, name in enumerate(feature_names)}
    locals_map = {**_SYMPY_FUNCS, **syms}
    try:
        expr = sp.sympify(str(program), locals=locals_map)
        expr = sp.expand(scale * expr)
        if round_coeffs is not None:
            expr = expr.xreplace(
                {n: round(float(n), round_coeffs)
                 for n in expr.atoms(sp.Float)}
            )
        # drop numerically negligible terms produced by GP constant fitting
        expr = sum(
            (t for t in sp.Add.make_args(expr)
             if not (t.is_number and abs(float(t)) < 10 ** (-round_coeffs))),
            sp.Integer(0),
        )
        return expr
    except Exception:
        return sp.Symbol("unparsed")


def _monomials(expr: sp.Expr) -> set:
    """Set of symbolic monomials (coefficient stripped) — the GP 'support'."""
    mons = set()
    for term in sp.Add.make_args(sp.expand(expr)):
        _, mon = term.as_coeff_Mul()
        if mon != 1:
            mons.add(str(mon))
        else:
            mons.add("1")
    return mons


def _r2(y, yp):
    ss_res = np.sum((y - yp) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    return float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan")


def discover_gp(trajs: list[Trajectory], cfg: GPConfig | None = None) -> GPResult:
    """Discover dx_i/dt = f(x) for each state via GP, with restart-based UQ."""
    from gplearn.genetic import SymbolicRegressor  # local import: heavy dep

    cfg = cfg or GPConfig()
    names = trajs[0].feature_names
    X, D = _stack(trajs, cfg.smooth)

    equations = []
    for i, target in enumerate(names):
        y_raw = D[:, i]
        # Standardize the target so the MAE scale is O(1) for every system; otherwise
        # the parsimony penalty (fixed) dominates fits on small-derivative systems and
        # GP collapses to a constant. We rescale the discovered expression back by sy.
        sy = float(np.std(y_raw))
        sy = sy if sy > 1e-12 else 1.0
        y = y_raw / sy
        best = None
        r2_all, mono_counts = [], {}
        for seed in range(cfg.n_restarts):
            est = SymbolicRegressor(
                population_size=cfg.population_size,
                generations=cfg.generations,
                function_set=list(cfg.function_set),
                parsimony_coefficient=cfg.parsimony_coefficient,
                p_crossover=cfg.p_crossover,
                p_subtree_mutation=cfg.p_subtree_mutation,
                p_hoist_mutation=cfg.p_hoist_mutation,
                p_point_mutation=cfg.p_point_mutation,
                max_samples=cfg.max_samples,
                const_range=cfg.const_range,
                random_state=seed,
                verbose=0,
                n_jobs=1,
            )
            est.fit(X, y)
            yp = est.predict(X) * sy          # back to physical units
            r2 = _r2(y_raw, yp)
            r2_all.append(r2)
            # rescale the standardized-space expression back to physical units
            expr = to_sympy(est._program, names, cfg.round_coeffs, scale=sy)
            for m in _monomials(expr):
                mono_counts[m] = mono_counts.get(m, 0) + 1
            length = int(est._program.length_)
            if best is None or r2 > best[0]:
                best = (r2, expr, length)

        mono_freq = {m: c / cfg.n_restarts for m, c in
                     sorted(mono_counts.items(), key=lambda kv: -kv[1])}
        equations.append(GPEquation(
            target=target,
            expr=best[1],
            r2=best[0],
            complexity=best[2],
            monomial_freq=mono_freq,
            r2_all=r2_all,
        ))

    return GPResult(equations=equations, input_names=names)
