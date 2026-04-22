import os
import math
import glob
import random
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool, cpu_count

import numpy as np
import pandas as pd
from scipy.signal import fftconvolve
import talib

from deap import base, creator, tools, gp
import operator

# === Basic settings ===
start_date = "2025-05-01"
end_date = "2025-08-14"
dates = pd.date_range(start=start_date, end=end_date).strftime("%Y-%m-%d")

# Provide this file locally; it is intentionally not committed to git.
ARTICLES_PATH = "../data/cleaned_articles_with_sentiment.csv"
ORDERBOOK_PATTERN = "../datasets/orderbook_history/future/BTCUSDT/{}_BTCUSDT_orderbooks_1s.csv"
CANDLES_PATTERN = "../datasets/future/BTCUSDT/BTCUSDT_BTCUSDT{}_1s_candles.csv"

# Parallelism knobs
io_workers = min(8, (os.cpu_count() or 4))   # threads for reading csvs
pool_size = max(1, (os.cpu_count() or 2) - 1)  # processes for GP evaluation

# Tuning for the convolution kernel:
# kernel will be built to +/- kernel_len seconds. Because exp decays quickly,
# using 6*tau covers e^-6 ~ 0.0025 of mass. Use min with series length.
tau = 400  # seconds (from your script)
kernel_scale = 6  # kernel length multiplier for tau -> kernel covers +/- kernel_scale*tau

# ---------------------------
# 1) Parallel CSV loading
# ---------------------------
def _read_csv_safe(path, usecols=None, dtype=None):
    try:
        return pd.read_csv(path, usecols=usecols, dtype=dtype)
    except Exception as e:
        # If a file is missing or corrupt, return empty DF and warn
        print(f"Warning reading {path}: {e}")
        return pd.DataFrame()

def _read_one_day(date):
    # choose columns/dtypes you need to speed reads; adapt if columns differ
    # We keep everything for candes/orderbooks but you can restrict for speed.
    orderbook_path = ORDERBOOK_PATTERN.format(date)
    candles_path = CANDLES_PATTERN.format(date)
    ob = _read_csv_safe(orderbook_path)
    if not ob.empty:
        ob["date"] = date
    cd = _read_csv_safe(candles_path)
    if not cd.empty:
        cd["date"] = date
    return ob, cd

orderbooks_list = []
candles_list = []
with ThreadPoolExecutor(max_workers=io_workers) as ex:
    futures = [ex.submit(_read_one_day, d) for d in dates]
    for f in futures:
        ob, cd = f.result()
        if not ob.empty:
            orderbooks_list.append(ob)
        if not cd.empty:
            candles_list.append(cd)

if not orderbooks_list or not candles_list:
    raise SystemExit("No orderbook/candles data loaded. Check paths.")

orderbooks_all = pd.concat(orderbooks_list, ignore_index=True)
candles_all = pd.concat(candles_list, ignore_index=True)

# ---------------------------
# 2) Prepare news per second
# ---------------------------
articles_with_sentiment = pd.read_csv(ARTICLES_PATH)
articles_with_sentiment['timestamp'] = (
    pd.to_datetime(articles_with_sentiment['published_time'], errors='coerce').dt.floor('s')
)

# Sum sentiment metrics per timestamp
news_per_second = (
    articles_with_sentiment
    .groupby('timestamp', as_index=True)
    .agg({
        'sentiment_score': 'sum',
        'sentiment_positive': 'sum',
        'sentiment_negative': 'sum',
        'sentiment_neutral': 'sum'
    })
)
news_per_second.index = pd.to_datetime(news_per_second.index, errors='coerce')

# Align candles to datetime index (seconds)
candles_all['timestamp'] = pd.to_datetime(candles_all['timestamp'], errors='coerce')
candles_all = candles_all.set_index('timestamp').sort_index()

full_index = pd.date_range(candles_all.index.min(), candles_all.index.max(), freq='s')
# Reindex news to full_index (missing seconds -> 0)
news_per_second = news_per_second.reindex(full_index).fillna(0)

# Merge candles and news (left join)
candles_with_news = candles_all.merge(
    news_per_second,
    left_index=True,
    right_index=True,
    how='left',
).fillna(0)

print("candles_with_news shape:", candles_with_news.shape)

# ---------------------------
# 3) Fast weighted sentiment via convolution
# ---------------------------
# We'll create a symmetric exponential kernel and convolve each numeric news series with it.
def compute_weighted_sentiments(candles_df, news_df, tau=400, kernel_scale=6):
    """Compute weighted_* columns using FFT convolution (fast).
    Weighted metric at time t = sum_{u} news(u) * exp(-|t-u|/tau)
    """
    n = len(news_df)
    # Choose kernel half-length (seconds)
    kernel_half = min(n, int(kernel_scale * tau))
    # Build symmetric kernel indices from -kernel_half .. +kernel_half
    lags = np.arange(-kernel_half, kernel_half + 1)
    kernel = np.exp(-np.abs(lags) / tau).astype('float64')
    kernel /= kernel.sum()  # normalization optional (keeps magnitude comparable)

    # Convert news columns to numpy arrays (float64)
    cols = ['sentiment_score', 'sentiment_positive', 'sentiment_negative', 'sentiment_neutral']
    out = {}
    for col in cols:
        arr = news_df[col].astype('float64').to_numpy()
        # fftconvolve arr with kernel, mode='same' -> weighted sum at each index
        conv = fftconvolve(arr, kernel, mode='same')
        out[f'weighted_{col}'] = conv
    # attach to candles_df aligned by index
    for k, v in out.items():
        v = v[:len(candles_df)]
        candles_df[k] = v
    return candles_df

candles_with_news = compute_weighted_sentiments(
    candles_with_news,
    news_per_second,
    tau=tau,
    kernel_scale=kernel_scale,
)
print("Weighted sentiment calculated")
# ---------------------------
# 4) Technical indicators (same as you had but vectorized & safer)
# ---------------------------
def calculate_technical_indicators(df, periods=[5, 10, 20, 50]):
    if df.empty or 'close' not in df.columns:
        return df
    df = df.copy()
    # ensure numeric
    df['close'] = pd.to_numeric(df['close'], errors='coerce').ffill().bfill()
    close = df['close'].values.astype('float64')

    for period in periods:
        if len(close) >= period:
            df[f'sma_{period}'] = talib.SMA(close, timeperiod=period)
            df[f'ema_{period}'] = talib.EMA(close, timeperiod=period)

    if len(close) >= 14:
        df['rsi_14'] = talib.RSI(close, timeperiod=14)
    if len(close) >= 26:
        macd, macd_signal, macd_hist = talib.MACD(close, fastperiod=12, slowperiod=26, signalperiod=9)
        df['macd'] = macd
        df['macd_signal'] = macd_signal
        df['macd_histogram'] = macd_hist
    if len(close) >= 20:
        bb_upper, bb_middle, bb_lower = talib.BBANDS(close, timeperiod=20, nbdevup=2, nbdevdn=2, matype=0)
        df['bb_upper'] = bb_upper
        df['bb_middle'] = bb_middle
        df['bb_lower'] = bb_lower
        # avoid divide-by-zero
        df['bb_width'] = (bb_upper - bb_lower) / (bb_middle + 1e-12)
        df['bb_position'] = (close - bb_lower) / ((bb_upper - bb_lower) + 1e-12)

    # returns / volatility
    df['price_change'] = df['close'].diff()
    df['price_change_pct'] = df['close'].pct_change()
    df['log_return'] = np.log(df['close'] / df['close'].shift(1))

    for period in [10, 20, 50]:
        if len(df) >= period:
            df[f'volatility_{period}'] = df['log_return'].rolling(window=period).std() * np.sqrt(period)

    # volume/trade features (ensure numeric)
    for col in ['buy_count', 'sell_count', 'trade_value', 'n_trades']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

    df['buy_sell_diff'] = df.get('buy_count', 0) - df.get('sell_count', 0)
    denom = (df.get('buy_count', 0) + df.get('sell_count', 0) + 1e-9)
    df['buy_sell_ratio'] = df.get('buy_count', 0) / denom
    df['trade_value_per_trade'] = df.get('trade_value', 0) / (df.get('n_trades', 0) + 1e-9)

    # sentiment EMA rolling
    for col in ['weighted_sentiment_score', 'weighted_sentiment_positive', 'weighted_sentiment_negative']:
        if col in df.columns:
            for period in [5, 10, 20]:
                df[f'{col}_ema_{period}'] = df[col].ewm(span=period, adjust=False).mean()

    return df

candles_with_news = calculate_technical_indicators(candles_with_news)
print("Technical indicators calculated")
# ---------------------------
# 5) Enrichment features (lag, returns, diffs)
# ---------------------------
def add_lagged_features(df, base_cols, lags=[1,3,5]):
    for col in base_cols:
        if col in df.columns:
            for lag in lags:
                df[f"{col}_lag_{lag}"] = df[col].shift(lag)
    return df

def add_return_features(df, horizons=[3,5,10,30]):
    for h in horizons:
        df[f"return_{h}"] = df["close"].pct_change(h)
    return df

def add_diff_features(df, cols=["close","volume","imbalance","buy_sell_diff"]):
    for col in cols:
        if col in df.columns:
            df[f"d_{col}"] = df[col].diff()
    return df

def add_ratio_features(df):
    if 'ema_5' in df.columns and 'ema_20' in df.columns:
        df["ema_diff_5_20"] = df["ema_5"] - df["ema_20"]
    if 'ema_10' in df.columns and 'ema_50' in df.columns:
        df["ema_diff_10_50"] = df["ema_10"] - df["ema_50"]
    if 'volatility_10' in df.columns and 'volatility_50' in df.columns:
        df["vol_ratio_10_50"] = df["volatility_10"] / (df["volatility_50"] + 1e-9)
    return df

def enrich_features(df):
    df = add_lagged_features(df,
        ["close","log_return","volume","imbalance","buy_sell_diff","sentiment_score","weighted_sentiment_score"],
        lags=[1,3,5])
    df = add_return_features(df, horizons=[3,5,10,30])
    df = add_diff_features(df, cols=["close","volume","imbalance","buy_sell_diff"])
    df = add_ratio_features(df)
    return df

candles_with_news = enrich_features(candles_with_news)

# Ensure numeric columns exist and are numeric; fill / clamp infs
candles_with_news = candles_with_news.replace([np.inf, -np.inf], np.nan).fillna(0)

# === Feature names - keep the same list you had (trim or expand if needed) ===
feature_names = [
 'open', 'high', 'low', 'close', 'volume', 'trade_value', 'n_trades',
 'buy_count', 'sell_count', 'buy_volume', 'sell_volume', 'imbalance',
 'avg_trade_size', 'price_max', 'price_min', 'tick_sum', 'unique_trades',
 'date', 'sentiment_score', 'sentiment_positive', 'sentiment_negative',
 'sentiment_neutral', 'weighted_sentiment_score',
 'weighted_sentiment_positive', 'weighted_sentiment_negative',
 'weighted_sentiment_neutral', 'sma_5', 'ema_5', 'sma_10', 'ema_10',
 'sma_20', 'ema_20', 'sma_50', 'ema_50', 'rsi_14', 'macd', 'macd_signal',
 'macd_histogram', 'bb_upper', 'bb_middle', 'bb_lower', 'bb_width',
 'bb_position', 'price_change', 'price_change_pct', 'log_return',
 'volatility_10', 'volatility_20', 'volatility_50', 'buy_sell_diff',
 'buy_sell_ratio', 'trade_value_per_trade',
 'weighted_sentiment_score_ema_5', 'weighted_sentiment_score_ema_10',
 'weighted_sentiment_score_ema_20', 'weighted_sentiment_positive_ema_5',
 'weighted_sentiment_positive_ema_10',
 'weighted_sentiment_positive_ema_20',
 'weighted_sentiment_negative_ema_5',
 'weighted_sentiment_negative_ema_10',
 'weighted_sentiment_negative_ema_20', 'close_lag_1', 'close_lag_3',
 'close_lag_5', 'log_return_lag_1', 'log_return_lag_3',
 'log_return_lag_5', 'volume_lag_1', 'volume_lag_3', 'volume_lag_5',
 'imbalance_lag_1', 'imbalance_lag_3', 'imbalance_lag_5',
 'buy_sell_diff_lag_1', 'buy_sell_diff_lag_3', 'buy_sell_diff_lag_5',
 'sentiment_score_lag_1', 'sentiment_score_lag_3',
 'sentiment_score_lag_5', 'weighted_sentiment_score_lag_1',
 'weighted_sentiment_score_lag_3', 'weighted_sentiment_score_lag_5',
 'return_3', 'return_5', 'return_10', 'return_30', 'd_close', 'd_volume',
 'd_imbalance', 'd_buy_sell_diff', 'ema_diff_5_20', 'ema_diff_10_50',
 'vol_ratio_10_50'
]

# Keep only feature_names that exist in the DF
feature_names = [c for c in feature_names if c in candles_with_news.columns]
print(candles_with_news.columns)
X_df = candles_with_news[feature_names].astype('float64')
horizon = 10
future_return = candles_with_news['close'].shift(-horizon) / candles_with_news['close'] - 1
y = future_return.ffill().bfill().astype(float)
print("X shape:", X_df.shape, "y shape:", y.shape)

# ---------------------------
# 6) Prepare arrays for GP (normalized)
# ---------------------------
# Using np arrays for speed in GP
X = X_df.values  # n_samples x n_features
feature_names_array = X_df.columns.to_list()
price = candles_with_news['close'].values.astype('float64')

# Normalization (zscore)
X_mean = X.mean(axis=0)
X_std = X.std(axis=0) + 1e-9
X = (X - X_mean) / X_std

# ---------------------------
# 7) GP / DEAP setup
# ---------------------------
OPERATORS = {
    "add": lambda a, b: a + b,
    "sub": lambda a, b: a - b,
    "mul": lambda a, b: a * b,
    "negative": lambda a: -a,
    # Use numpy's ufuncs (they operate elementwise on numpy arrays returned by gp.compile)
    "sin": np.sin,
    "cos": np.cos,
    "tanh": np.tanh,
}

pset = gp.PrimitiveSet("MAIN", X.shape[1])
pset.addPrimitive(OPERATORS['add'], 2, name='add')
pset.addPrimitive(OPERATORS['sub'], 2, name='sub')
pset.addPrimitive(OPERATORS['mul'], 2, name='mul')
pset.addPrimitive(OPERATORS['negative'], 1, name='negative')
pset.addPrimitive(np.sin, 1)
pset.addPrimitive(np.cos, 1)
pset.addPrimitive(np.tanh, 1)

# Terminals -> feature names
pset.renameArguments(**{f'ARG{i}': feature_names_array[i] for i in range(X.shape[1])})

# DEAP types
creator.create("FitnessMax", base.Fitness, weights=(1.0,))
creator.create("Individual", gp.PrimitiveTree, fitness=creator.FitnessMax)

toolbox = base.Toolbox()
toolbox.register("expr", gp.genHalfAndHalf, pset=pset, min_=2, max_=4)
toolbox.register("individual", tools.initIterate, creator.Individual, toolbox.expr)
toolbox.register("population", tools.initRepeat, list, toolbox.individual)

# Global caches and data for workers - will be visible to child processes after fork (POSIX)
global_data = {
    "X": X,
    "price": price,
    "pset": pset
}

# Cache compiled signals & fitness to avoid recompute
alphas_cache = {}

def eval_sharpe_net_cached(individual, fee=0.0001):
    """Evaluate Sharpe ratio net of trading fees for compiled individual.
       Returns a single-value tuple (fitness,) for DEAP.
    """
    ind_id = str(individual)
    if ind_id in alphas_cache:
        return (alphas_cache[ind_id][1],)

    # compile individual to a function: expects arrays for each feature column
    func = gp.compile(individual, global_data["pset"])
    # Passing columns as separate arrays: func returns array-shaped signal
    try:
        signal = func(*[global_data["X"][:, i] for i in range(global_data["X"].shape[1])])
        signal = np.nan_to_num(signal, nan=0.0, posinf=0.0, neginf=0.0)
    except Exception as e:
        # invalid function (domain error) -> very low fitness
        print(f"Compile/execute error for individual: {e}")
        alphas_cache[ind_id] = (np.zeros(len(global_data["price"])), -10.0)
        return ( -10.0, )

    complexity_penalty = len(individual) * 1e-4
    position = np.sign(signal).astype('float64')

    # returns array (n-1)
    price = global_data["price"]
    ret = position[:-1] * (price[1:] - price[:-1]) / (price[:-1] + 1e-12)

    # trading cost = fee * changes in position / 2 (you used that formula)
    trades = np.abs(np.diff(position))
    trade_costs = (trades / 2.0) * fee
    trade_costs = trade_costs[:len(ret)]

    ret_adj = ret - trade_costs
    # annualize by sqrt(252) - note: for second-level data, this is approximate
    if ret_adj.size == 0:
        sharpe_net = -10.0
    else:
        sharpe_net = (np.mean(ret_adj) / (np.std(ret_adj) + 1e-9)) * np.sqrt(252)
    fitness_val = sharpe_net - complexity_penalty
    alphas_cache[ind_id] = (signal, float(fitness_val))
    return (float(fitness_val),)

# Register base genetic operators
toolbox.register("evaluate", eval_sharpe_net_cached)
toolbox.register("select", tools.selTournament, tournsize=3)
toolbox.register("mate", gp.cxOnePoint)
toolbox.register("expr_mut", gp.genFull, min_=0, max_=2)
toolbox.register("mutate", gp.mutUniform, expr=toolbox.expr_mut, pset=pset)

# Size/height limits - avoids bloat
toolbox.decorate("mate", gp.staticLimit(key=operator.attrgetter("height"), max_value=6))
toolbox.decorate("mutate", gp.staticLimit(key=operator.attrgetter("height"), max_value=6))
toolbox.decorate("mate", gp.staticLimit(key=len, max_value=60))
toolbox.decorate("mutate", gp.staticLimit(key=len, max_value=60))

# ---------------------------
# Parallel GP evaluation using Pool
# ---------------------------
def _pool_map_init(X_arr, price_arr, pset_obj):
    """Initializer for pool workers: populate global_data in worker processes."""
    global global_data
    global_data = {"X": X_arr, "price": price_arr, "pset": pset_obj}

# Evolution parameters (tune for your hardware)
pop_size = 500
n_gen = 40
cxpb = 0.7
mutpb = 0.2

population = toolbox.population(n=pop_size)

# Create pool and register toolbox.map to pool.map to parallelize evaluation inside DEAP loop
with Pool(processes=pool_size, initializer=_pool_map_init, initargs=(X, price, pset)) as pool:
    toolbox.register("map", pool.map)

    all_programs = []
    for gen in range(n_gen):
        # Selection
        offspring = toolbox.select(population, len(population))
        offspring = list(map(toolbox.clone, offspring))

        # Crossover
        for child1, child2 in zip(offspring[::2], offspring[1::2]):
            if random.random() < cxpb:
                toolbox.mate(child1, child2)
                del child1.fitness.values
                del child2.fitness.values

        # Mutation
        for mutant in offspring:
            if random.random() < mutpb:
                toolbox.mutate(mutant)
                del mutant.fitness.values

        # Evaluate invalid individuals with parallel map
        invalid_ind = [ind for ind in offspring if not ind.fitness.valid]
        if invalid_ind:
            fitnesses = list(toolbox.map(toolbox.evaluate, invalid_ind))
            for ind, fit in zip(invalid_ind, fitnesses):
                ind.fitness.values = fit

        # Replace population
        population[:] = offspring

        fits = [ind.fitness.values[0] for ind in population]
        print(f"Gen {gen}: max Sharpe {np.max(fits):.4f}, mean Sharpe {np.mean(fits):.4f}")

        all_programs.extend(offspring)

# ---------------------------
# 8) Collect signals & deduplicate by correlation
# ---------------------------
formulas = [str(ind) for ind in all_programs if str(ind) in alphas_cache]
# Build matrix signals: n_samples x n_formulas (watch memory)
signals = np.column_stack([alphas_cache[f][0] for f in formulas]) if formulas else np.zeros((len(price), 0))

# Gather sharpe values
sharpe_vals = np.array([alphas_cache[f][1] for f in formulas])

# Sort formulas by sharpe desc
sorted_idx = np.argsort(sharpe_vals)[::-1]
signals_sorted = signals[:, sorted_idx] if signals.size else signals
formulas_sorted = np.array(formulas)[sorted_idx] if len(formulas) else np.array([])

# Greedy selection by correlation threshold
from scipy.stats import pearsonr
threshold = 0.6
chunk_size = 500
selected_idx = []

n_features = signals_sorted.shape[1] if signals_sorted.size else 0
for start in range(0, n_features, chunk_size):
    end = min(start + chunk_size, n_features)
    chunk = signals_sorted[:, start:end]
    for i in range(chunk.shape[1]):
        keep = True
        xi = chunk[:, i]
        for j in selected_idx:
            xj = signals_sorted[:, j]
            # Pearsonr on constant arrays will fail -> handle gracefully
            try:
                corr, _ = pearsonr(xi, xj)
            except Exception:
                corr = 0.0
            if abs(corr) > threshold:
                keep = False
                break
        if keep:
            selected_idx.append(start + i)

independent_signals = signals_sorted[:, selected_idx] if selected_idx else np.zeros((len(price), 0))
independent_formulas = formulas_sorted[selected_idx] if selected_idx else []

df_out = pd.DataFrame(independent_signals, columns=independent_formulas)
df_out.to_csv('alphas.csv', index=False)
print("Saved alphas.csv with", df_out.shape[1], "columns.")
