import pandas as pd
import numpy as np
from itertools import combinations, product
from concurrent.futures import ProcessPoolExecutor
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import train_test_split
dataset = pd.read_csv("2023-09-16_futures.csv")
features = [col for col in dataset.columns if col not in ['future_return', 'target']]
for col in dataset.columns:
    dataset[col] = pd.to_numeric(dataset[col], errors='coerce')
    dataset[col] = dataset[col].ffill().bfill()
X = dataset[features]
y = dataset['target']
X_train, X_val, y_train, y_val = train_test_split(X[features], y, test_size=0.2, shuffle=False)

features = ['open', 'high', 'low', 'close', 'volume', 'trade_value', 'n_trades',
       'buy_count', 'sell_count', 'buy_volume', 'sell_volume', 'imbalance',
       'avg_trade_size', 'price_max', 'price_min', 'tick_sum', 'unique_trades',
       'sentiment_score', 'sentiment_positive', 'sentiment_negative',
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
       'weighted_sentiment_negative_ema_20']
# print(X_val['momentum_5'], X_val['weighted_sentiment_negative'])
# momentum_5_minus_weighted_sentiment_negative = X_val['momentum_5'].values - X_val['weighted_sentiment_negative'].values
# mi = mutual_info_classif(momentum_5_minus_weighted_sentiment_negative.reshape(-1,1), y_val, discrete_features=False)[0]
# print(mi)

def op_plus(a, b):
    return a + b

def op_minus(a, b):
    return a - b

def op_div(a, b):
    return np.divide(a, b, out=np.zeros_like(a), where=b!=0)

def op_mult(a, b):
    return a * b

operations = [
    ('plus', op_plus),
    ('minus', op_minus),
    ('div', op_div),
    ('mult', op_mult)
]

def generate_feature_pair(args):
    """Generate and score one feature."""
    (f1, f2, op_name, op_func, X, y) = args
    a, b = X[f1].values, X[f2].values
    new_feature = op_func(a, b)
    mi = mutual_info_classif(new_feature.reshape(-1,1), y, discrete_features=False)[0]
    return f'{f1}_{op_name}_{f2}', new_feature, mi

def feature_generator(features, X, y, top_n=50, n_jobs=4):
    args_list = []
    for f1, f2 in combinations(features, 2):
        for op_name, op_func in operations:
            args_list.append((f1, f2, op_name, op_func, X, y))

    # parallel evaluation
    with ProcessPoolExecutor(max_workers=n_jobs) as executor:
        results = list(executor.map(generate_feature_pair, args_list))

    # assemble results
    names = [r[0] for r in results]
    arrays = [r[1] for r in results]
    mis = [r[2] for r in results]

    df_features = pd.DataFrame(np.array(arrays).T, columns=names, index=X.index)
    mi_df = pd.DataFrame({'feature': names, 'mi': mis}).sort_values('mi', ascending=False)

    # select top features
    top_features = mi_df.head(top_n)['feature'].tolist()
    return df_features[top_features], mi_df

if __name__ == "__main__":
    X_new, mi_df = feature_generator(features, X_val, y_val, top_n=50, n_jobs=8)
    mi_df.to_csv('mi_df.csv')
    X_new.to_csv('X_new.csv')