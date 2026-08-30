# Anweshan — SINDy Discovery Pipeline

Data-driven recovery of governing equations for the *"Discovering the Laws Hidden in
Data"* dataset. One methodology, run unchanged across every regime and on the hidden
system (as the evaluation protocol requires — no bespoke per-system model).

## Method → literature mapping
- **Core:** SINDy — Brunton, Proctor & Kutz, *PNAS* 2016. Sparse regression on a
  polynomial candidate library (`PolynomialLibrary` + `STLSQ`). Repo: `dynamicslab/pysindy`.
- **Noise / irregular / partial robustness:** `SmoothedFiniteDifference` derivatives;
  irregular time passed as an explicit `t` array; missing values (`partial_noisy`)
  interpolated per-state before fitting. Optional temporal **weak form**
  (`WeakPDELibrary`, `--weak`) — WSINDy, Messenger & Bortz 2021.
- **Uncertainty / "flag unreliable discovery":** `EnsembleOptimizer` bagging →
  per-coefficient **inclusion probability** and coefficient std. Ensemble-SINDy,
  Fasel, Kutz, Brunton & Proctor, *Proc. R. Soc. A* 2022. A **distilled model** keeps
  only terms with inclusion probability ≥ 0.9, turning UQ into a robust point estimate.

## Files
- `data.py` — regime-agnostic loader (irregular time, missing-value interpolation).
- `discover.py` — `discover()` fits SINDy (+ensemble) to one/more trajectories;
  `rollout_error()` gives one-step & rollout RMSE on held-out ICs. `DiscoveryConfig`
  holds all knobs.
- `run.py` — CLI: benchmarks + validation, regime sweep, and hidden-system mode.

## Usage
```bash
DATA="/path/to/Anweshan_Long_PS_Participant_Dataset_v1.1"

# Benchmarks, one regime, with validation on held-out ICs:
python run.py --data-root "$DATA" --regime dense_clean

# Robust ensemble run on a noisy regime (inclusion probs + distilled model):
python run.py --data-root "$DATA" --regime dense_noisy --system SYS_C_LORENZ

# Every regime -> results/coefficients.csv (coef, std, inclusion_prob per term):
python run.py --data-root "$DATA" --sweep

# Final methodology on the hidden system (no equations expected):
python run.py --data-root "$DATA" --hidden --regime dense_clean

# Per-equation confidence tiering (fits across degrees, checks fit + form stability):
python run.py --data-root "$DATA" --hidden --regime dense_clean --report-confidence
python run.py --data-root "$DATA" --system SYS_C_LORENZ --report-confidence --degrees 2,3,4
```

## `--report-confidence` — reliability tiers
Fits the same methodology across polynomial degrees (default 2,3) and labels each
state equation, turning "flag unreliable discovery" into an automatic verdict:

- **CONFIDENT** — R² ≥ 0.5 at every degree **and** identical significant support
  (form does not change as the library grows). *Trust it.*
- **NON-IDENTIFIABLE** — strong fit (R² ≥ 0.5) but the support changes with degree.
  The numerical derivative is explained, but the symbolic form is not unique — usually
  collinear near-constant features (report the parsimonious form + flag).
- **UNRECOVERABLE** — R² < 0.5 at every degree. No polynomial in the observed states
  explains this state's dynamics; flag, don't guess.

Support comparison uses a *relative* magnitude cut (2% of each equation's largest
coefficient) so a negligible spurious term can't flip the verdict.

Calibration: on `SYS_C_LORENZ` dense_clean it returns **3/3 CONFIDENT**; on the hidden
system it returns **dx1 NON-IDENTIFIABLE, dx2 UNRECOVERABLE, dx3 CONFIDENT**
(`dx3 = 0.25 x2 − 0.081 x3`).

## Recovery on benchmarks (dense_clean, degree 2, threshold 0.02)
| System | Recovered | Truth |
|---|---|---|
| SYS_A damped oscillator | `dx1=x2`, `dx2=-x1-0.12 x2` | linear damped oscillator ✓ |
| SYS_B predator-prey | `dx1=1.10 x1-0.045 x1x2`, `dx2=-0.90 x2+0.025 x1x2` | Lotka-Volterra ✓ |
| SYS_C Lorenz | `dx1=10(x2-x1)`, `dx2=28 x1-x2-x1x3`, `dx3=x1x2-2.67 x3` | σ=10, ρ=28, β=8/3 ✓ |

## Key knobs (`DiscoveryConfig` / CLI)
- `--threshold` (0.02): raw STLSQ sparsity threshold. Lower keeps small true terms
  (predator-prey); ensemble inclusion probability prunes the resulting junk.
- `--degree` (2): polynomial library degree (Lorenz/LV need only quadratic).
- `--no-ensemble`, `--no-smooth`, `--weak`, `--n-models`.

Note: `normalize_columns` is off by default — it inflates high-magnitude columns
(e.g. Lorenz `x1^2`) and lets spurious terms survive thresholding.
