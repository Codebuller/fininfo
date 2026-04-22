import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge

prices = pd.read_parquet("binance_futures_prices.parquet")
funding = pd.read_parquet("binance_futures_funding.parquet")
oi = pd.read_parquet("binance_futures_oi.parquet")

prices["date"] = prices["close_time"].dt.floor("D")

daily = (
    prices
    .groupby(["symbol", "date"])
    .agg(
        close=("close", "last"),
        volume=("quote_volume", "sum"),
    )
    .reset_index()
)

daily["ret_1d"] = (
    daily
    .groupby("symbol")["close"]
    .transform(lambda x: np.log(x).diff())
)


daily["target_fwd1"] = (
    daily
    .groupby("symbol")["ret_1d"]
    .shift(-1)
)

def add_price_features(df, mom_windows=(7, 30, 90), vol_window=30, liq_window=7):
    df = df.sort_values(["symbol", "date"]).copy()
    g = df.groupby("symbol")

    # моментумы
    for w in mom_windows:
        df[f"mom_{w}d"] = g["close"].transform(lambda x: np.log(x).diff(w))

    # вола (по 1d ретёрнам)
    df[f"vol_{vol_window}d"] = g["ret_1d"].transform(
        lambda x: x.rolling(vol_window).std()
    )

    # ликвидность — средний объем
    df[f"liq_{liq_window}d"] = g["volume"].transform(
        lambda x: x.rolling(liq_window).mean()
    )

    return df

daily = add_price_features(daily)

funding["date"] = funding["fundingTime"].dt.floor("D")

fund_daily = (
    funding
    .groupby(["symbol", "date"])
    .agg(funding_mean=("fundingRate", "mean"))
    .reset_index()
)

# rolling по funding
fund_daily = fund_daily.sort_values(["symbol", "date"]).copy()
g = fund_daily.groupby("symbol")
for w in (3, 7, 14):
    fund_daily[f"fund_{w}d"] = g["funding_mean"].transform(
        lambda x: x.rolling(w).mean()
    )

fund_daily = fund_daily.drop(columns=["funding_mean"])


oi["time"] = pd.to_datetime(oi["time"], utc=True)
oi["date"] = oi["time"].dt.floor("D")

oi_daily = (
    oi
    .groupby(["symbol", "date"])
    .agg(
        oi_last=("sumOpenInterest", "last"),
        oi_mean=("sumOpenInterest", "mean"),
    )
    .reset_index()
)

oi_daily = oi_daily.sort_values(["symbol", "date"]).copy()
g = oi_daily.groupby("symbol")

oi_daily["oi_chg_3d"] = g["oi_last"].transform(
    lambda x: np.log(x).diff(3)
)
oi_daily["oi_chg_7d"] = g["oi_last"].transform(
    lambda x: np.log(x).diff(7)
)

# merge всё по (symbol, date)
feat = (
    daily
    .merge(fund_daily, on=["symbol", "date"], how="left")
    .merge(oi_daily, on=["symbol", "date"], how="left")
)

# выкидываем первые дни, где фичи пустые
min_cols = [
    c for c in feat.columns
    if c.startswith(("mom_", "vol_", "liq_", "fund_", "oi_"))
]
feat = feat.dropna(subset=min_cols + ["target_fwd1"]).copy()

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

feature_cols = min_cols  # все фичи

X = feat[feature_cols].values
y = feat["target_fwd1"].values

model = Pipeline([
    ("scaler", StandardScaler()),
    ("ridge", Ridge(alpha=5.0))
])

model.fit(X, y)


# берём последнюю дату, на которую есть фичи
last_date = feat["date"].max()
latest = feat[feat["date"] == last_date].copy()

X_latest = latest[feature_cols].values
mu_raw = model.predict(X_latest)  # shape: [n_symbols]

latest["mu_raw"] = mu_raw


mu_cap = 0.02      # максимум +/-2% на период предсказания (1 день)
shrink_alpha = 0.2 # сколько доверяем сигналу

# 1) clip
latest["mu_clipped"] = latest["mu_raw"].clip(-mu_cap, mu_cap)

# 2) shrink к 0
latest["mu_shrunk"] = shrink_alpha * latest["mu_clipped"]

# 3) cross-sectional нейтрализация (без directional bet на весь рынок)
mean_mu = latest["mu_shrunk"].mean()
latest["mu_hat"] = latest["mu_shrunk"] - mean_mu

print(latest["mu_hat"].head(10))

latest.to_csv("latest.csv", index=False)