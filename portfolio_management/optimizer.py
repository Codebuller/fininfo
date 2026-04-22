"""
Return/VaR selector with feature-based mu_hat from Binance parquet data.

Files expected in current directory:
- binance_futures_prices.parquet
- binance_futures_funding.parquet
- binance_futures_oi.parquet
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import cvxpy as cp
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# ====== constants ======

TRADING_COSTS = 1e-3
EPS = 1e-9
VAR_Z = 1.6448536269514722  # 95% one-sided z-score

PRICES_PATH = Path("binance_futures_prices.parquet")
FUNDING_PATH = Path("binance_futures_funding.parquet")
OI_PATH = Path("binance_futures_oi.parquet")


# ====== config ======

@dataclass
class VarRatioSelectorConfig:
    lookback: int = 252             # days of history for cov + mu model
    rebalance_every: int = 10
    min_assets: int = 5
    max_assets: int = 30
    cov_ridge: float = 1e-6
    target_vol: Optional[float] = 0.01
    solver: str = "SCS"

    # mu_hat model hyperparams
    mu_cap: float = 0.10            # max |forecast| over rebalance horizon
    shrink_alpha: float = 0.25      # shrinkage of mu towards 0
    min_train_obs: int = 200        # min rows in training window
    min_train_symbols: int = 5      # min unique symbols in training window


# ====== utility functions ======

def daily_returns_from_net(net_returns: pd.DataFrame) -> pd.Series:
    if net_returns.empty:
        return pd.Series(dtype=float)
    summed = net_returns.fillna(0.0).sum(axis=1)
    return summed.fillna(0.0)


def summarize_returns(daily_returns: pd.Series) -> Dict[str, float]:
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


def compute_strategy_net_returns(
    positions: pd.DataFrame,
    pct_change: pd.DataFrame,
) -> pd.DataFrame:
    # веса на день t применяются к доходностям t (weights lagged by 1)
    weight_shift = positions.shift(1).fillna(0.0)
    gross = pct_change * weight_shift
    fees = positions.diff().abs().fillna(0.0) * TRADING_COSTS
    net_returns = gross - fees
    return net_returns


def evaluate_positions(
    positions: pd.DataFrame,
    pct_change: pd.DataFrame,
) -> Dict[str, object]:
    net_returns = compute_strategy_net_returns(positions, pct_change)
    daily = daily_returns_from_net(net_returns)
    return {
        "net_returns": net_returns,
        "daily_returns": daily,
        "curve": daily.cumsum(),
        "summary": summarize_returns(daily),
    }


# ====== data loading from parquet ======

def load_from_parquet(
    prices_path: Path = PRICES_PATH,
    funding_path: Path = FUNDING_PATH,
    oi_path: Path = OI_PATH,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load Binance futures data from parquet:
    - prices: long (symbol, close_time, close, quote_volume, ...)
    - funding: funding history
    - oi: open interest history

    Returns:
        pct_change: wide [date x symbol] daily close pct-change
        daily: long [symbol, date, close, volume]
        funding: raw funding df
        oi: raw oi df
    """
    if not prices_path.exists():
        raise FileNotFoundError(f"Prices parquet not found: {prices_path}")
    if not funding_path.exists():
        raise FileNotFoundError(f"Funding parquet not found: {funding_path}")
    if not oi_path.exists():
        raise FileNotFoundError(f"OI parquet not found: {oi_path}")

    prices = pd.read_parquet(prices_path)
    funding = pd.read_parquet(funding_path)
    oi = pd.read_parquet(oi_path)

    # ensure datetimes
    prices["close_time"] = pd.to_datetime(prices["close_time"], utc=True)
    prices["date"] = prices["close_time"].dt.floor("D")

    # daily close + volume per symbol
    daily = (
        prices
        .groupby(["symbol", "date"])
        .agg(
            close=("close", "last"),
            volume=("quote_volume", "sum"),
        )
        .reset_index()
        .sort_values(["symbol", "date"])
    )

    # wide close -> pct_change (реализованные доходности для бэктеста)
    close_wide = daily.pivot(index="date", columns="symbol", values="close").sort_index()
    pct_change = close_wide.pct_change().fillna(0.0)

    # normalize timestamps
    funding["fundingTime"] = pd.to_datetime(funding["fundingTime"], utc=True)
    oi["time"] = pd.to_datetime(oi["time"], utc=True)

    return pct_change, daily, funding, oi


# ====== feature engineering & mu_hat ======

def build_feature_panel(
    daily: pd.DataFrame,
    funding: pd.DataFrame,
    oi: pd.DataFrame,
    cfg: VarRatioSelectorConfig,
) -> Tuple[pd.DataFrame, list]:
    """
    Build long panel with features and target for mu model.

    target(i, t) = log-return на горизонте rebalance_every:
        log(P_{t+h} / P_t), где h = rebalance_every.

    ВАЖНО:
    - price-based фичи обязательны;
    - funding / OI считаем "мягкими": если их нет, ставим 0 (нейтральное значение),
      а не выкидываем строку.
    """
    horizon = max(1, cfg.rebalance_every)

    # 1) базовый df: одна строка на (symbol, date)
    df = (
        daily
        .copy()
        .sort_values(["symbol", "date"])
    )

    df["close"] = df["close"].astype(float)
    df["volume"] = df["volume"].astype(float)

    g = df.groupby("symbol")

    # 1d log-ретёрн
    df["ret_1d"] = g["close"].transform(lambda x: np.log(x).diff())

    # моментумы
    for w in (7, 30, 90):
        df[f"mom_{w}d"] = g["close"].transform(
            lambda x, w=w: np.log(x).diff(w)
        )

    # волатильность (30d)
    vol_w = 30
    df[f"vol_{vol_w}d"] = g["ret_1d"].transform(
        lambda x, w=vol_w: x.rolling(w).std()
    )

    # ликвидность (7d avg volume)
    liq_w = 7
    df[f"liq_{liq_w}d"] = g["volume"].transform(
        lambda x, w=liq_w: x.rolling(w).mean()
    )

    # target считаем ЗДЕСЬ, на чистых ценах
    df["target"] = g["close"].transform(
        lambda p, h=horizon: np.log(p.shift(-h)) - np.log(p)
    )

    # 2) funding features (optional, мягкие)
    if not funding.empty:
        f = funding.copy()
        f["fundingTime"] = pd.to_datetime(f["fundingTime"], utc=True)
        f["date"] = f["fundingTime"].dt.floor("D")

        fund_daily = (
            f.groupby(["symbol", "date"])
             .agg(funding_mean=("fundingRate", "mean"))
             .reset_index()
             .sort_values(["symbol", "date"])
        )

        fg = fund_daily.groupby("symbol")
        for w in (3, 7, 14):
            fund_daily[f"fund_{w}d"] = fg["funding_mean"].transform(
                lambda x, w=w: x.rolling(w).mean()
            )

        fund_daily = fund_daily.drop(columns=["funding_mean"])
        df = df.merge(fund_daily, on=["symbol", "date"], how="left")

    # 3) OI features (optional, мягкие)
    if not oi.empty:
        o = oi.copy()
        o["time"] = pd.to_datetime(o["time"], utc=True)
        o["date"] = o["time"].dt.floor("D")

        oi_val_col = None
        for cand in ("sumOpenInterest", "openInterest", "openInterestUsd", "openInterestValue"):
            if cand in o.columns:
                oi_val_col = cand
                break

        if oi_val_col is not None:
            oi_daily = (
                o.groupby(["symbol", "date"])
                 .agg(oi_last=(oi_val_col, "last"))
                 .reset_index()
                 .sort_values(["symbol", "date"])
            )

            og = oi_daily.groupby("symbol")
            oi_daily["oi_chg_3d"] = og["oi_last"].transform(
                lambda x: np.log(x).diff(3)
            )
            oi_daily["oi_chg_7d"] = og["oi_last"].transform(
                lambda x: np.log(x).diff(7)
            )

            df = df.merge(oi_daily, on=["symbol", "date"], how="left")
        else:
            print("[WARN] No suitable OI value column found; skipping OI features.")

    # 4) список фичей
    feature_cols = [
        c for c in df.columns
        if c.startswith(("mom_", "vol_", "liq_", "fund_", "oi_"))
    ]
    print(feature_cols)

    # price-based фичи должны быть без NaN для train; funding/OI заполним нулями
    # (0 = нейтральный сигнал)
    df = df.sort_values(["date", "symbol"]).copy()

    # сначала выкинем строки, где даже price-based фичи нет (самый ранний прогрев)
    base_cols = [c for c in feature_cols if c.startswith(("mom_", "vol_", "liq_"))]
    df = df.dropna(subset=base_cols).copy()

    # funding / oi фичи заполняем 0, чтобы не выкидывать наблюдения
    df[feature_cols] = df[feature_cols].fillna(0.0)

    return df, feature_cols




def compute_mu_hat_panel(
    feat: pd.DataFrame,
    feature_cols: list,
    cfg: VarRatioSelectorConfig,
) -> pd.DataFrame:
    """
    Walk-forward cross-sectional mu_hat:

    Для каждой даты d:
      - train: (date in [d - lookback, d)) & target not NaN
      - model: Ridge(features -> target)
      - predict: μ_hat(i, d) для всех symbol на d
      - стабилизация: clip + shrink + center по cross-section
    """
    feat = feat.sort_values(["date", "symbol"]).copy()
    dates = np.sort(feat["date"].unique())

    records = []

    for d in dates:
        start = d - pd.Timedelta(days=cfg.lookback)

        train_mask = (
            (feat["date"] >= start)
            & (feat["date"] < d)
            & (feat["target"].notna())
        )
        train = feat[train_mask]

        if train.empty:
            continue

        # разнообразие по именам
        if train["symbol"].nunique() < cfg.min_train_symbols:
            continue

        # требование по количеству наблюдений — но без харакири
        if len(train) < cfg.min_train_obs:
            # если данных мало, просто пропускаем ранние даты,
            # позже окно накопит достаточно.
            continue

        cross = feat[feat["date"] == d].copy()
        if cross.empty:
            continue

        X_train = train[feature_cols].values
        y_train = train["target"].values

        # если таргет весь нулевой/NaN — смысла нет
        if not np.isfinite(y_train).any():
            continue

        model = Pipeline([
            ("scaler", StandardScaler(with_mean=True, with_std=True)),
            ("ridge", Ridge(alpha=5.0)),
        ])
        model.fit(X_train, y_train)

        X_cross = cross[feature_cols].values
        mu_raw = model.predict(X_cross)

        # stabilisation
        mu_clipped = np.clip(mu_raw, -cfg.mu_cap, cfg.mu_cap)
        mu_shrunk = cfg.shrink_alpha * mu_clipped
        if len(mu_shrunk):
            mu_center = float(mu_shrunk.mean())
        else:
            mu_center = 0.0
        mu_final = mu_shrunk - mu_center

        for sym, mu_i in zip(cross["symbol"].values, mu_final):
            if np.isfinite(mu_i):
                records.append((d, sym, float(mu_i)))

    if not records:
        print(
            "[WARN] mu_hat panel is empty. "
            f"Check params: lookback={cfg.lookback}, "
            f"rebalance_every={cfg.rebalance_every}, "
            f"min_train_obs={cfg.min_train_obs}, "
            f"symbols={feat['symbol'].nunique()}, "
            f"dates={feat['date'].nunique()}."
        )
        return pd.DataFrame()

    mu_hat = (
        pd.DataFrame(records, columns=["date", "symbol", "mu_hat"])
        .pivot(index="date", columns="symbol", values="mu_hat")
        .sort_index()
    )
    return mu_hat



# ====== risk model ======

def ledoit_wolf_cov(values: np.ndarray) -> np.ndarray:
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
    if window_values.shape[0] <= 1:
        n = window_values.shape[1]
        return np.eye(n)

    values = np.nan_to_num(window_values.values, nan=0.0, posinf=0.0, neginf=0.0)
    Sigma = ledoit_wolf_cov(values)
    Sigma = 0.5 * (Sigma + Sigma.T)
    if ridge > 0:
        Sigma += np.eye(Sigma.shape[0]) * ridge
    return Sigma


# ====== optimiser ======

def solve_var_ratio_socp(
    mu: np.ndarray,
    cov: np.ndarray,
    cfg: VarRatioSelectorConfig,
) -> np.ndarray:
    """
    Maximise expected return under long-only + normalisation.
    VaR/vol constraint можно вернуть, если нужно более жёстко.
    """
    n = mu.shape[0]
    if n == 0:
        return np.zeros(0)

    clean_mu = np.nan_to_num(mu, nan=0.0, posinf=0.0, neginf=0.0)
    if np.all(np.abs(clean_mu) <= EPS):
        return np.zeros(n)

    cov = np.nan_to_num(cov, nan=0.0, posinf=0.0, neginf=0.0)
    cov = 0.5 * (cov + cov.T)

    w = cp.Variable(n)

    # потенциальный VaR/vol budget (пока не включен в constraints)
    var_limit = (1 / VAR_Z) ** 2
    # if cfg.target_vol is not None and cfg.target_vol > 0:
    #     var_limits.append(cfg.target_vol**2)
    # var_budget = min(var_limits)

    objective = cp.Maximize(clean_mu @ w)
    constraints = [
        cp.sum(w) == 1.0,
        w >= 0.0,
        cp.quad_form(w, cov) <= var_limit,
    ]

    problem = cp.Problem(objective, constraints)
    try:
        solver_attr = getattr(cp, cfg.solver)
        problem.solve(solver=solver_attr, warm_start=True)
    except Exception:
        problem.solve(warm_start=True)

    if problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) or w.value is None:
        return np.zeros(n)

    return np.asarray(w.value).reshape(-1)


def choose_assets(scores: np.ndarray, cfg: VarRatioSelectorConfig) -> np.ndarray:
    """
    Choose top-N by |weight| respecting min/max assets.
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


# ====== portfolio construction with mu_hat over time ======

def build_var_ratio_positions(
    cfg: VarRatioSelectorConfig,
    pct_change: pd.DataFrame,
    mu_hat: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    Walk-forward ребаланс:
    - каждые rebalance_every дней считаем ковариацию по окну lookback
    - берём μ_hat на эту дату (если есть), иначе fallback = mean return окна
    - решаем QP на universe + отдельно на выбранном подмножестве
    """
    pct_change = pct_change.copy()
    n_assets = len(pct_change.columns)

    positions = pd.DataFrame(0.0, index=pct_change.index, columns=pct_change.columns)

    total_obs = len(pct_change)
    if total_obs <= 1:
        return positions

    effective_lookback = min(cfg.lookback, total_obs - 1)
    effective_lookback = max(effective_lookback, 2)

    allocations = np.zeros(n_assets)

    for idx, (date, _) in enumerate(pct_change.iterrows()):
        ready = idx >= effective_lookback
        should_rebalance = ready and ((idx - effective_lookback) % cfg.rebalance_every == 0)

        if should_rebalance:
            window_slice = pct_change.iloc[idx - effective_lookback : idx]

            cov = compute_covariance(
                window_values=window_slice,
                ridge=cfg.cov_ridge,
            )

            # μ из панели, если есть, иначе средний ретёрн из окна
            if mu_hat is not None and date in mu_hat.index:
                mu_row = mu_hat.loc[date].reindex(pct_change.columns)
                mu = np.nan_to_num(mu_row.values, nan=0.0)
            else:
                mu = window_slice.mean(axis=0).values

            universe_weights = solve_var_ratio_socp(mu, cov, cfg)
            selected = choose_assets(universe_weights, cfg)

            allocations = np.zeros(n_assets)
            if selected.size:
                cov_subset = cov[np.ix_(selected, selected)]
                mu_subset = mu[selected]
                subset_weights = solve_var_ratio_socp(mu_subset, cov_subset, cfg)
                allocations[selected] = subset_weights

        positions.iloc[idx] = allocations

    return positions


def run_var_ratio_selector(
    cfg: Optional[VarRatioSelectorConfig] = None,
    pct_change: Optional[pd.DataFrame] = None,
    mu_hat: Optional[pd.DataFrame] = None,
) -> dict[str, object]:
    if cfg is None:
        cfg = VarRatioSelectorConfig()
    positions = build_var_ratio_positions(cfg, pct_change, mu_hat)
    aligned_pct_change = pct_change.loc[positions.index, positions.columns]
    return evaluate_positions(positions, aligned_pct_change)

def main() -> None:
    cfg = VarRatioSelectorConfig()
    pct_change, daily, funding, oi = load_from_parquet()
    feat, fcols = build_feature_panel(daily, funding, oi, cfg)
    mu_hat = compute_mu_hat_panel(feat, fcols, cfg) 
    results = run_var_ratio_selector(cfg, pct_change=pct_change, mu_hat=mu_hat)
    summary = results["summary"]

    print("Return/VaR selector backtest with μ_hat from parquet features")
    print(
        f"lookback={cfg.lookback} rebalance_every={cfg.rebalance_every} "
        f"min_assets={cfg.min_assets} max_assets={cfg.max_assets}"
    )
    for key, value in summary.items():
        print(f"{key}: {value:.6f}")


if __name__ == "__main__":
    main()
