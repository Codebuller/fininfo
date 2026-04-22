import os
import requests
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed

# ------------------- User Variables -------------------
MARKET_TYPE = "future"  # "spot" or "future"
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
START_DATE = "2023-01-18"
END_DATE = "2025-09-14"
SAVE_ROOT = "../orderbook_history"
BASE_URL = "https://quote-saver.bycsi.com/orderbook/linear"  # future linear example
DEPTHS = [200, 500, 1000]
MAX_WORKERS = 1  # number of threads
# ------------------------------------------------------

# Generate date list
start_day = datetime.strptime(START_DATE, "%Y-%m-%d")
end_day = datetime.strptime(END_DATE, "%Y-%m-%d")
date_list = []
current_day = start_day
while current_day <= end_day:
    date_list.append(current_day.strftime("%Y-%m-%d"))
    current_day += timedelta(days=1)

# Create folder if not exists
def make_folder(path):
    os.makedirs(path, exist_ok=True)

# Download a single file with depth fallback
def download_file_with_depth(url_template, save_path_template, depths):
    for depth in depths:
        url = url_template.format(depth=depth)
        save_path = save_path_template.format(depth=depth)
        if os.path.exists(save_path):
            print(f"Skipped (already exists): {save_path}")
            return
        try:
            r = requests.get(url, stream=True)
            if r.status_code == 200:
                with open(save_path, "wb") as f:
                    for chunk in r.iter_content(chunk_size=8192):
                        f.write(chunk)
                print(f"Saved: {save_path} (depth {depth})")
                return
        except Exception as e:
            print(f"Error downloading {url}: {e}")
    print(f"All depths failed for {url_template.format(depth='?')}")


# Generate all download tasks
def generate_tasks():
    tasks = []
    for ticker in TICKERS:
        save_dir = os.path.join(SAVE_ROOT, MARKET_TYPE, ticker)
        make_folder(save_dir)
        for day in date_list:
            # Keep {depth} placeholder, don't format yet
            url_template = f"{BASE_URL}/{ticker}/{day}_{ticker}_ob{{depth}}.data.zip"
            save_path_template = os.path.join(save_dir, f"{day}_{ticker}_ob{{depth}}.data.zip")
            tasks.append((url_template, save_path_template))
    return tasks

# Main parallel download
def main():
    tasks = generate_tasks()
    print(f"Total files to download: {len(tasks)}")
    
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_to_task = {}
        for url_template, save_path_template in tasks:
            future = executor.submit(download_file_with_depth, url_template, save_path_template, DEPTHS)
            future_to_task[future] = (url_template, save_path_template)

        for future in as_completed(future_to_task):
            try:
                future.result()
            except Exception as e:
                url, path = future_to_task[future]
                print(f"Failed: {url}, {e}")

if __name__ == "__main__":
    main()




