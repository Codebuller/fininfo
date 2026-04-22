import pandas as pd
import os
from glob import glob
import gc

# === НАСТРОЙКИ ===
TOKEN = "BTCUSDT"
DATA_DIR = f"../datasets/future/{TOKEN}"   # где лежат BTCUSDT_*_1s_candles.csv
OUTPUT_FILE = os.path.join(DATA_DIR, f"{TOKEN}_merged_1s_candles.csv")

# === СБОР СПИСКА ФАЙЛОВ ===
files = sorted(glob(os.path.join(DATA_DIR, f"{TOKEN}_*_1s_candles.csv")))
print(f"Найдено файлов: {len(files)}")

# === СЛИЯНИЕ ===
first = True  # чтобы заголовок был только у первого файла
for file in files:
    print(f"Обрабатываю {file} ...")
    df = pd.read_csv(file)
    
    # Если timestamp в строках, конвертируем
    if 'timestamp' in df.columns:
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df = df.sort_values('timestamp')
    
    # Дописываем в общий файл
    df.to_csv(OUTPUT_FILE, mode='a', header=first, index=False)
    first = False
    
    # Чистим память
    del df
    gc.collect()

print(f"Готово! Итоговый файл: {OUTPUT_FILE}")
