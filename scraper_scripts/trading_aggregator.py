from re import S
import pandas as pd
import os
import numpy as np
import warnings
import gc
warnings.simplefilter(action='ignore', category=FutureWarning)
from glob import glob
base_dir = "../trading_history"
token = "BTCUSDT"
trade_input = os.path.join(base_dir, "future", token, f"{token}2024-12-07.csv.gz")
ROLLING_WINDOW = 5
SAVE_DIR = f"../datasets/future/{token}"
RAW_DATA_DIR = f"../trading_history/future/{token}"
os.makedirs(SAVE_DIR, exist_ok=True)

def process_file(file_path):
    df = pd.read_csv(file_path, header=None,skiprows=1, compression='gzip',low_memory=False)
    df.rename(columns={
        0: 'timestamp',
        1: 'symbol',
        2: 'side',
        3: 'size',
        4: 'price',  
        5: 'tickDirection',
        6: 'trdMatchID',
        7: 'grossValue',
        8: 'homeNotional',
        9: 'foreignNotional'
    }, inplace=True)
    df['timestamp'] = pd.to_datetime(df['timestamp'].astype(str), unit='s')
    df.set_index('timestamp', inplace=True)
    
    tick_map = {'PlusTick':1, 'MinusTick':-1, 'ZeroPlusTick':0.5, 'ZeroMinusTick':-0.5}
    df['tick_num'] = df['tickDirection'].map(tick_map)
    
    candles = df['price'].resample('1s').ohlc()
    candles['volume'] = df['homeNotional'].resample('1s').sum()
    candles['trade_value'] = df['foreignNotional'].resample('1s').sum()
    
    candles['close'] = candles['close'].ffill()
    candles['open'] = candles['open'].ffill()
    candles['high'] = candles['high'].ffill()
    candles['low'] = candles['low'].ffill()
    candles['volume'] = candles['volume'].ffill()
    candles['trade_value'] = candles['trade_value'].ffill()
    
    candles['n_trades'] = df.resample('1s').size()
    candles['buy_count'] = df[df['side']=='Buy'].resample('1s').size()
    candles['sell_count'] = df[df['side']=='Sell'].resample('1s').size()
    candles['buy_volume'] = df[df['side']=='Buy']['homeNotional'].resample('1s').sum()
    candles['sell_volume'] = df[df['side']=='Sell']['homeNotional'].resample('1s').sum()
    candles['imbalance'] = (candles['buy_volume'] - candles['sell_volume']) / \
                            (candles['buy_volume'] + candles['sell_volume'])
    candles['imbalance'] = candles['imbalance'].ffill()
    candles['avg_trade_size'] = df['homeNotional'].resample('1s').mean().ffill()
    candles['price_max'] = df['price'].resample('1s').max()
    candles['price_min'] = df['price'].resample('1s').min()
    candles['tick_sum'] = df['tick_num'].resample('1s').sum()
    candles['unique_trades'] = df['trdMatchID'].resample('1s').nunique()
    
    candles = candles.fillna(0)
    
    return candles

def main():
    files = sorted(glob(os.path.join(RAW_DATA_DIR, "*.csv.gz")))
    all_candles = pd.DataFrame()
    
    for file in files:
        date = file.split("/")[-1].split(".")[0]
        print(f"Processing {file} ...")
        if os.path.exists(os.path.join(SAVE_DIR, f"{token}_{date}_1s_candles.csv")):
            print(f"Skipped (already exists): {os.path.join(SAVE_DIR, f'{token}_{date}_1s_candles.csv')}")
            continue
        candles = process_file(file)
        candles.to_csv(os.path.join(SAVE_DIR, f"{token}_{date}_1s_candles.csv"), mode='a')
    
    print(f"Saved aggregated candles to {SAVE_DIR}/{token}_1s_candles.csv")

if __name__ == "__main__":
    main()