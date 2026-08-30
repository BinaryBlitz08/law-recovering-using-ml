"""
Data ingestion for the Anweshan "Discovering the Laws Hidden in Data" dataset.

Handles every observation regime with a single code path:
    dense_clean, sparse_clean, dense_noisy, sparse_noisy,
    irregular_noisy, partial_noisy (missing values in one state var).

A trajectory is returned as (t, X) where
    t : 1-D float array of (possibly irregular) time stamps
    X : (n_samples, n_states) float array of observed states
Column layout is discovered from the header: x1, x2 [, x3].
"""

from __future__ import annotations

import glob
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

STATE_COLS = ["x1", "x2", "x3"]


@dataclass
class Trajectory:
    system: str          # e.g. SYS_A_DAMPED_OSCILLATOR / HIDDEN
    traj_id: str         # e.g. TR01
    regime: str          # e.g. dense_noisy
    t: np.ndarray        # (n,)
    X: np.ndarray        # (n, d)
    feature_names: list[str]
    had_missing: bool    # True if we interpolated missing state values (partial regime)
    path: str

    @property
    def n_states(self) -> int:
        return self.X.shape[1]


def _parse_name(path: str) -> tuple[str, str, str]:
    """SYS_A_DAMPED_OSCILLATOR__TR01__dense_clean.csv -> (system, traj, regime)."""
    base = os.path.basename(path)[:-4]  # strip .csv
    parts = base.split("__")
    if len(parts) == 3:
        return parts[0], parts[1], parts[2]
    # HIDDEN_TR01__dense_clean.csv style
    if len(parts) == 2:
        head, regime = parts
        if "_" in head:
            sys, traj = head.rsplit("_", 1)
            return sys, traj, regime
        return head, "", regime
    return base, "", ""


def load_trajectory(path: str, interpolate_missing: bool = True) -> Trajectory:
    """Load one CSV into a Trajectory, cleaning irregular time and missing values."""
    df = pd.read_csv(path)
    system, traj_id, regime = _parse_name(path)

    present = [c for c in STATE_COLS if c in df.columns]

    # Sort by time (irregular regimes are not guaranteed monotone) and drop dup timestamps.
    df = df.sort_values("time").drop_duplicates(subset="time").reset_index(drop=True)

    t = df["time"].to_numpy(dtype=float)
    X = df[present].to_numpy(dtype=float)

    had_missing = bool(np.isnan(X).any())
    if had_missing and interpolate_missing:
        # Fill NaNs per-column against the (irregular) time axis so the state matrix
        # is complete. This is the "partial_noisy" case: one state var has gaps.
        for j in range(X.shape[1]):
            col = X[:, j]
            mask = ~np.isnan(col)
            if mask.sum() >= 2 and (~mask).any():
                X[~mask, j] = np.interp(t[~mask], t[mask], col[mask])
        # Any all-NaN edge rows that could not be interpolated -> drop.
        good = ~np.isnan(X).any(axis=1)
        t, X = t[good], X[good]

    return Trajectory(
        system=system,
        traj_id=traj_id,
        regime=regime,
        t=t,
        X=X,
        feature_names=present,
        had_missing=had_missing,
        path=path,
    )


def load_group(
    data_dir: str,
    system: str | None = None,
    regime: str | None = None,
    interpolate_missing: bool = True,
) -> list[Trajectory]:
    """Load all trajectories in a folder, optionally filtered by system/regime."""
    trajs = []
    for path in sorted(glob.glob(os.path.join(data_dir, "*.csv"))):
        tr = load_trajectory(path, interpolate_missing=interpolate_missing)
        if system and tr.system != system:
            continue
        if regime and tr.regime != regime:
            continue
        trajs.append(tr)
    return trajs


def systems_in(data_dir: str) -> list[str]:
    """Distinct system names available in a folder."""
    names = set()
    for path in glob.glob(os.path.join(data_dir, "*.csv")):
        names.add(_parse_name(path)[0])
    return sorted(names)


def is_uniform(t: np.ndarray, rtol: float = 1e-3) -> bool:
    """Whether the time grid is (near) uniform — decides finite-diff vs interpolation."""
    if len(t) < 3:
        return True
    dt = np.diff(t)
    return bool(np.allclose(dt, dt[0], rtol=rtol))
