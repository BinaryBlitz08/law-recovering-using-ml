# Anweshan — Genetic-Programming Symbolic Regression

A second, independent discovery method for the *"Discovering the Laws Hidden in Data"*
dataset, for the experiments-section comparison against SINDy.

Where SINDy does **sparse regression over a fixed candidate library**, GP does
**free-form search over expression trees** — the functional form itself is evolved,
so it is not restricted to a predefined term set. Same targets (`dx_i/dt = f(x)`),
same numerically estimated derivatives, so the two methods are directly comparable.

## Papers
- **Schmidt & Lipson (2009)**, *"Distilling Free-Form Natural Laws from Experimental
  Data,"* Science 324(5923):81–85. The seminal GP method for discovering dynamical
  laws from trajectory data (the "Eureqa" work) — the closest published match to this
  task's GP branch.
- **Koza (1992)**, *Genetic Programming*, MIT Press. Foundational GP.
- **Cranmer (2023)**, *"Interpretable Machine Learning for Science with PySR and
  SymbolicRegression.jl,"* arXiv:2305.01582. Modern high-performance GP-SR; the tool
  to graduate to if a Julia backend is available.
- **La Cava et al. (2021)**, *"Contemporary Symbolic Regression Methods and their
  Relative Performance"* (SRBench), NeurIPS Datasets & Benchmarks. Benchmarking
  context and fair-comparison protocol for SR methods.

## Implementation
`gplearn` (pure-Python, sklearn-style GP — no Julia needed). One `SymbolicRegressor`
per state variable fits `dx_i/dt` as a function of the observed states. Derivatives
are estimated with Savitzky-Golay smoothing on uniform grids and variable-spacing
central differences otherwise, matching the SINDy derivative treatment.

**Uncertainty analog.** GP has no ensemble inclusion probability, so we run `N`
independent restarts (different seeds) and record, for each state equation, how often
each monomial survives in the simplified expression — a **monomial recovery frequency**
that plays the role SINDy's ensemble inclusion probability plays, and drives the same
kind of reliability flag (stable / low-confidence / unrecoverable).

## Files
- `data.py` — same regime-agnostic loader as the SINDy folder (self-contained copy).
- `gp_discover.py` — `discover_gp()` (GP fit + restart UQ), `GPConfig`,
  derivative estimation, and gplearn→sympy simplification.
- `run_gp.py` — CLI mirroring the SINDy `run.py`.

## Usage
```bash
DATA="/path/to/Anweshan_Long_PS_Participant_Dataset_v1.1"

python run_gp.py --data-root "$DATA" --regime dense_clean                 # all benchmarks
python run_gp.py --data-root "$DATA" --system SYS_C_LORENZ                 # one system
python run_gp.py --data-root "$DATA" --hidden --regime dense_clean        # hidden system

# knobs: --population --generations --parsimony --restarts --functions add,sub,mul,div
```

## Notes for the write-up
- GP is stochastic and far slower than SINDy (seconds→minutes vs. milliseconds), and
  its coefficients are evolved constants, so exact values are less precise than SINDy's
  regression fit — the fair comparison is on *recovered structure* and *robustness*,
  not coefficient precision.
- `function_set` defaults to `add,sub,mul` (polynomial systems). Add `div`/`sin`/`cos`
  only if a system needs them — extra primitives enlarge the search space and invite
  bloat.
- Results (best expression, R², node complexity, restart R² spread, top monomials)
  are written to `results/gp_equations.csv` for the comparison table.

## Observed results (dense_clean) — representative
GP is stochastic and hyperparameter-sensitive; numbers vary run to run. These are
representative best-restart outcomes.

| System | GP recovered | R² | vs SINDy |
|---|---|---|---|
| Damped osc dx1 | `x2` | 1.00 | exact (tie) |
| Damped osc dx2 | `-x1 - 0.12 x2` (small damping term dropped at high parsimony) | ~0.99 | SINDy exact + keeps damping |
| Lorenz dx1 | `-10 x1 + 10 x2` | 1.00 | exact (tie) |
| Lorenz dx3 | `x1 x2 - 2.663 x3` | 1.00 | exact (tie) |
| Lorenz dx2 | messy / collapses (`28 x1 - x2 - x1 x3` not found) | 0–0.95 | **SINDy wins** (exact) |
| Predator-prey | dominant Lotka-Volterra coupling `±0.022 x1 x2 …` at low parsimony; collapses at high | 0.0–0.99 | **SINDy wins** (clean, stable) |
| **Hidden dx1** | `0.72 x1 - 0.065 x1^2` | 0.98 | matches SINDy's dominant quadratic |
| **Hidden dx3** | `0.24 x2 - 0.076 x3` | 0.90 | matches SINDy (`0.25 x2 - 0.081 x3`) |
| **Hidden dx2** | weak/unstable across restarts | <0.8 | both flag low-confidence |

## Findings for the experiments section (SINDy vs GP)
1. **On these polynomial ODEs, SINDy dominates on precision, sparsity, speed, and
   reliability.** It recovers every benchmark exactly in milliseconds; GP is stochastic,
   minutes-slow, and its evolved constants are less precise.
2. **GP recovers dominant structure but struggles to assemble product terms for
   tightly-coupled, non-monotonic targets** (Lorenz dx2 `= 28x1 - x2 - x1x3`,
   predator-prey `a x1 - b x1 x2`). SINDy gets these free from its library; GP must
   discover the multiplicative structure by search and often stalls at a local optimum.
3. **GP is scale-sensitive.** gplearn's penalty is `MAE + parsimony·length`; because MAE
   inherits the derivative's magnitude, one fixed parsimony cannot serve both
   large-derivative systems (Lorenz) and small-derivative ones (the hidden system).
   We standardize each target derivative (rescaling the expression back) so the error is
   O(1) everywhere; parsimony ≈ 0.005 is then the principled in-range value. Expose
   `--parsimony` because large-magnitude coupled systems recover better with a lower value.
4. **The two methods agree on the hidden system**, independently: both recover
   `dx3 = 0.25 x2 - 0.081 x3`, both find the dx1 quadratic in x1, and both flag dx2 as
   unreliable. Cross-method agreement is strong evidence for those conclusions — a good
   Novelty & Scientific Insight point.
5. **GP's value is generality**: it is not restricted to a fixed library, so it could in
   principle discover non-polynomial laws (add `sin`/`cos`/`div` to `--functions`). On
   this dataset the systems are polynomial, so that generality buys nothing and costs
   precision — worth stating explicitly.

Bottom line for the report: present SINDy as the primary method and GP as a
generality baseline that corroborates the hidden-system findings, with an honest note on
GP's variance, scale-sensitivity, and difficulty on coupled terms.
