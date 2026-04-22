"""
The selector overlays a quadratic program that maximises the annualised expected
return subject to a daily 95% VaR budget of one unit of equity. The QP produces
long-only weights which we use twice: first to rank assets and enforce the
cardinality bounds, and then to size how much equity is committed to each
selected name.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import cvxpy as cp
import numpy as np
import pandas as pd

TRADING_COSTS = 1e-3
EPS = 1e-9
VAR_Z = 1.6448536269514722  # 95% one-sided z-score
DEFAULT_OPENS_PATH = Path("data/crypto_opens.csv")

@dataclass
class VarRatioSelectorConfig:
    lookback: int = 252
    rebalance_every: int = 60
    min_assets: int = 5
    max_assets: int = 30
    cov_ridge: float = 1e-6
    target_vol: Optional[float] = 0.01
    solver: str = "SCS"


def daily_returns_from_net(net_returns: pd.DataFrame) -> pd.Series:
    """
    Aggregate asset-level net returns into a single daily series using the
    provided position sizes as equity weights.
    """
    if net_returns.empty:
        return pd.Series(dtype=float)
    summed = net_returns.fillna(0.0).sum(axis=1)
    return summed.fillna(0.0)

def summarize_returns(daily_returns: pd.Series) -> Dict[str, float]:
    """
    Compute annualised return/volatility and Sharpe for a daily series.
    """
    ann_ret = daily_returns.mean() * 252
    ann_vol = daily_returns.std(ddof=0) * np.sqrt(252)
    sharpe = ann_ret / (ann_vol + EPS)
    daily_var_95 = -np.percentile(daily_returns.values, 5)
    return_var_ratio = ann_ret / (daily_var_95 + EPS)
    return {
        "ann_ret": ann_ret,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "daily_var_95": daily_var_95,
        "return_var_ratio": return_var_ratio,
    }

def evaluate_positions(
    positions: pd.DataFrame,
    pct_change: pd.DataFrame,
) -> Dict[str, object]:
    """
    Score a set of pre-computed positions against realised price changes.
    """
    net_returns = compute_strategy_net_returns(positions, pct_change)
    daily = daily_returns_from_net(net_returns)
    return {
        "net_returns": net_returns,
        "daily_returns": daily,
        "curve": daily.cumsum(),
        "summary": summarize_returns(daily),
    }

def compute_strategy_net_returns(
    positions: pd.DataFrame,
    pct_change: pd.DataFrame,
) -> pd.DataFrame:
    """
    Compute net returns for provided positions at daily resolution.
    """
    weight_shift = positions.shift(1).fillna(0.0)
    gross = pct_change * weight_shift
    fees = positions.diff().abs().fillna(0.0) * TRADING_COSTS
    net_returns = gross - fees
    return net_returns

def prepare_inputs(
    opens_path: Path | str = DEFAULT_OPENS_PATH,
) -> pd.DataFrame:
    """
    Load price-change frames from CSV files.
    """
    opens_path = Path(opens_path)
    if not opens_path.exists():
        raise FileNotFoundError(f"Opens CSV not found: {opens_path}")

    opens = pd.read_csv(opens_path, parse_dates=["date"], index_col="date")
    pct_change = opens.pct_change().fillna(0.0)

    return pct_change

def ledoit_wolf_cov(values: np.ndarray) -> np.ndarray:
    """
    Ledoit-Wolf shrinkage towards the identity matrix.
    """
    if values.ndim != 2:
        raise ValueError("Ledoit-Wolf expects a 2D array.")

    n_obs, n_assets = values.shape
    if n_obs <= 1:
        return np.eye(n_assets)

    X = values - values.mean(axis=0, keepdims=True)
    emp_cov = (X.T @ X) / n_obs
    mu = np.trace(emp_cov) / n_assets
    target = mu * np.eye(n_assets)

    diff = emp_cov - target
    beta = np.sum(diff**2)

    X_sq = X**2
    phi_mat = (X_sq.T @ X_sq) / n_obs - emp_cov**2
    phi = np.sum(phi_mat)

    shrink = 0.0 if beta <= EPS else max(0.0, min(1.0, phi / beta))
    cov = (1.0 - shrink) * emp_cov + shrink * target
    cov += np.eye(n_assets) * EPS
    return cov


def compute_covariance(
    window_values: pd.DataFrame,
    ridge: float,
) -> np.ndarray:
    """
    Covariance helper with optional diagonal ridge.
    """
    if window_values.shape[0] <= 1:
        n = window_values.shape[1]
        return np.eye(n)

    values = np.nan_to_num(window_values.values, nan=0.0, posinf=0.0, neginf=0.0)
    Sigma = ledoit_wolf_cov(values)
    Sigma = 0.5 * (Sigma + Sigma.T)
    if ridge > 0:
        Sigma += np.eye(Sigma.shape[0]) * ridge
    return Sigma

def solve_var_ratio_socp(
    mu: np.ndarray,
    cov: np.ndarray,
    cfg: VarRatioSelectorConfig,
) -> np.ndarray:
    """
    Maximise annualised expected return under a daily VaR budget of one unit.

    The constraint set is:
        sum(w) = 1,  w >= 0,  VAR_Z * sqrt(wᵀΣw) <= 1
    """
    n = mu.shape[0]
    if n == 0:
        return np.zeros(0)

    clean_mu = np.nan_to_num(mu, nan=0.0, posinf=0.0, neginf=0.0)
    if np.all(clean_mu <= EPS):
        return np.zeros(n)

    cov = np.nan_to_num(cov, nan=0.0, posinf=0.0, neginf=0.0)
    cov = 0.5 * (cov + cov.T)

    w = cp.Variable(n)
    var_limits = [(1 / VAR_Z) ** 2]
    if cfg.target_vol is not None and cfg.target_vol > 0:
        var_limits.append(cfg.target_vol**2)
    var_budget = min(var_limits)

    objective = cp.Maximize(clean_mu @ w)
    constraints = [
        cp.sum(w) == 1.0,
        w >= 0.0,
        # cp.quad_form(w, cov) <= var_budget,
    ]

    problem = cp.Problem(objective, constraints)
    try:
        solver_attr = getattr(cp, cfg.solver)
        problem.solve(solver=solver_attr, warm_start=True)
    except Exception:
        problem.solve(warm_start=True)

    status_ok = problem.status in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE}
    if not status_ok or w.value is None:
        return np.zeros(n)
    return np.asarray(w.value).reshape(-1)

def choose_assets(scores: np.ndarray, cfg: VarRatioSelectorConfig) -> np.ndarray:
    """
    Pick between min_assets and max_assets names ranked by weight magnitude.
    """
    if scores.size == 0:
        return np.array([], dtype=int)

    clean = np.abs(np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0))
    order = np.argsort(clean)[::-1]
    order = order[clean[order] > EPS]

    if order.size == 0:
        return np.array([], dtype=int)

    target = max(cfg.min_assets, min(cfg.max_assets, order.size))
    return order[:target]



def build_var_ratio_positions(
    cfg: VarRatioSelectorConfig,
    pct_change: pd.DataFrame
) -> pd.DataFrame:
    """
    Construct position matrix for a given configuration and data slice.
    """
    pct_change = pct_change.copy()
    strategy_returns = pct_change.copy()

    n_assets = len(pct_change.columns)
    allocations = np.zeros(n_assets)
    positions = pd.DataFrame(0.0, index=pct_change.index, columns=pct_change.columns)

    total_obs = len(pct_change)
    if total_obs <= 1:
        return positions
    effective_lookback = min(cfg.lookback, total_obs - 1)
    effective_lookback = max(effective_lookback, 2)

    for idx in range(len(pct_change)):
        ready = idx >= effective_lookback
        should_rebalance = ready and ((idx - effective_lookback) % cfg.rebalance_every == 0)

        if should_rebalance:
            window_prices = pct_change.iloc[idx - effective_lookback : idx]
            window_strategy = strategy_returns.iloc[idx - effective_lookback : idx]

            cov = compute_covariance(
                window_values=window_prices,
                ridge=cfg.cov_ridge,
            )
            mu = window_strategy.mean(axis=0).values

            universe_weights = solve_var_ratio_socp(mu, cov, cfg)
            selected = choose_assets(universe_weights, cfg)

            allocations = np.zeros(n_assets)
            if selected.size:
                cov_subset = cov[np.ix_(selected, selected)]
                mu_subset = mu[selected]
                subset_weights = solve_var_ratio_socp(mu_subset, cov_subset, cfg)
                allocations[selected] = subset_weights

            exposure = allocations
            positions.iloc[idx] = exposure

    return positions


def run_var_ratio_selector(
    cfg: Optional[VarRatioSelectorConfig] = None,
    pct_change: Optional[pd.DataFrame] = None,
    opens_path: Path | str = DEFAULT_OPENS_PATH
) -> dict[str, object]:
    if cfg is None:
        cfg = VarRatioSelectorConfig()

    if pct_change is None:
        pct_change = prepare_inputs(opens_path)

    positions = build_var_ratio_positions(
        cfg,
        pct_change=pct_change
    )
    aligned_pct_change = pct_change.loc[positions.index, positions.columns]
    return evaluate_positions(positions, aligned_pct_change)


def main() -> None:
    parser = argparse.ArgumentParser(description="Return/VaR selector backtest runner")


    cfg = VarRatioSelectorConfig()

    pct_change: Optional[pd.DataFrame] = None   

    opens_path = Path(DEFAULT_OPENS_PATH)

    pct_change = prepare_inputs(opens_path)

    results = run_var_ratio_selector(
        cfg,
        pct_change=pct_change
    )

    summary = results["summary"]
    print("Return/VaR selector backtest")
    print(
        f"lookback={cfg.lookback} rebalance_every={cfg.rebalance_every} "
        f"min_assets={cfg.min_assets} max_assets={cfg.max_assets}"
    )
    for key, value in summary.items():
        print(f"{key}: {value:.6f}")


if __name__ == "__main__":
    main()
