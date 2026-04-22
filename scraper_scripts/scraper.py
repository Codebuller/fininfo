from pybit.unified_trading import HTTP
import os
from datetime import datetime, timedelta
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed
from os.path import join
from dotenv import load_dotenv

# ------------------- Config -------------------
dotenv_path = join(os.path.dirname(__file__), '.env')
load_dotenv(dotenv_path)

TICKERS = [
    'BTCUSDT', 'ETHUSDT', 'BNBUSDT', 'SOLUSDT', 'XRPUSDT',
    'ADAUSDT', 'DOGEUSDT', 'AVAXUSDT', 'DOTUSDT', 'LINKUSDT',
    'MATICUSDT', 'LTCUSDT', 'BCHUSDT', 'UNIUSDT',
    'ATOMUSDT', 'ETCUSDT', 'XLMUSDT', 'ALGOUSDT',
    'FILUSDT', 'ICPUSDT', 'AAVEUSDT', 'THETAUSDT',
    'EOSUSDT', 'FTMUSDT', 'AXSUSDT',
    'EGLDUSDT', 'NEARUSDT', 'FLOWUSDT', 'SANDUSDT', 'MANAUSDT',
    'GALAUSDT', 'APEUSDT', 'DYDXUSDT', 'CRVUSDT', 'LDOUSDT',
    'QNTUSDT', 'GRTUSDT', 'RUNEUSDT', '1INCHUSDT', 'MKRUSDT',
    'COMPUSDT', 'ZECUSDT',
]

START_DATE = "2023-09-14"
SAVE_DIR = "../trading_history/future"  # future можно добавить аналогично
MAX_WORKERS = 1  # количество параллельных потоков
# --------------------------------------------

# Ensure directories exist
os.makedirs(SAVE_DIR, exist_ok=True)
for ticker in TICKERS:
    os.makedirs(os.path.join(SAVE_DIR, ticker), exist_ok=True)

# Generate date range from start date to yesterday
start_day = datetime.strptime(START_DATE, "%Y-%m-%d")
end_day = datetime.now() - timedelta(days=1)
date_list = [start_day + timedelta(days=i) for i in range((end_day - start_day).days + 1)]

# Function to download a single file
def download_file(ticker, day):
    day_str = day.strftime("%Y-%m-%d")
    filename = f"{ticker}{day_str}.csv.gz"
    url = f"https://public.bybit.com/trading/{ticker}/{filename}"
    save_path = os.path.join(SAVE_DIR, ticker, filename)
    
    if os.path.exists(save_path):
        print(f"Skipped (already exists): {save_path}")
        return

    try:
        r = requests.get(url, stream=True, timeout=30)
        if r.status_code == 200:
            with open(save_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=8192):
                    f.write(chunk)
            print(f"Saved: {save_path}")
        else:
            print(f"File not found (HTTP {r.status_code}): {url}")
    except Exception as e:
        print(f"Error downloading {url}: {e}")

# Parallel downloading
with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
    futures = []
    for ticker in TICKERS:
        for day in date_list:
            futures.append(executor.submit(download_file, ticker, day))

    for future in as_completed(futures):
        future.result()
