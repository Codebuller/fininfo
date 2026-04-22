import requests
from datetime import datetime, timedelta
from dateutil import parser
import pandas as pd

BASE_API = "https://www.coindesk.com/wp-json/cd/v1/articles"
sections = ["markets", "business", "policy", "tech", "features"]  # adjust as needed

two_years_ago = datetime.now() - timedelta(days=365*2)
articles = []

for section in sections:
    page = 1
    while True:
        params = {
            "per_page": 20,
            "page": page,
            "section": section
        }
        response = requests.get(BASE_API, params=params)
        if response.status_code != 200:
            break

        data = response.json()
        if not data:
            break

        stop = False
        for item in data:
            try:
                title = item.get("title", "").strip()
                link = item.get("url")
                date = parser.parse(item.get("published_at"))

                if date < two_years_ago:
                    stop = True
                    break

                articles.append({
                    "title": title,
                    "link": link,
                    "date": date.strftime("%Y-%m-%d"),
                    "section": section
                })
            except:
                continue

        if stop:
            break
        page += 1

# Save to CSV
df = pd.DataFrame(articles)
df.to_csv("coindesk_2years_articles.csv", index=False)
print(f"Scraped {len(articles)} articles from CoinDesk.")
