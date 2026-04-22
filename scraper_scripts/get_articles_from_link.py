import pandas as pd
import asyncio
import aiohttp
import random
import trafilatura
from dateutil import parser as dateparser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from bs4 import BeautifulSoup

MIN_TEXT_LEN = 300
parsed_articles_amount = 0

async def fetch_html(session, url):
    try:
        async with session.get(url, timeout=10) as resp:
            if resp.status == 200:
                return await resp.text()
            else:
                print(f"Skipped {url} status {resp.status}")
    except Exception as e:
        print(f"Error fetching {url}: {e}")
    return None

async def crawl_links(links):
    """Async check alive links."""
    alive_links = []
    async with aiohttp.ClientSession(headers={"User-Agent": random.choice(USER_AGENTS)}) as session:
        tasks = [fetch_html(session, link) for link in links]
        htmls = await asyncio.gather(*tasks)
        for link, html in zip(links, htmls):
            if html:
                alive_links.append(link)
    return alive_links

def parse_article(url):
    try:
        downloaded = trafilatura.fetch_url(url)
        if not downloaded:
            return None
        md = trafilatura.extract_metadata(downloaded)
        # print(downloaded)
        soup = BeautifulSoup(downloaded, "lxml")
        published_time = None
        if soup.find("meta", property="article:published_time"):
            published_time = soup.find("meta", property="article:published_time").get("content")
        else:
            published_time = getattr(md, "date", None)
        text = trafilatura.extract(downloaded)
        if not text or len(text) < MIN_TEXT_LEN:
            return None
        title = getattr(md, "title", None) if md else None
        if published_time:
            try:
                published_time = dateparser.parse(published_time).isoformat()
            except:
                pass
        global parsed_articles_amount
        print(parsed_articles_amount)
        parsed_articles_amount += 1
        return {"url": url, "title": title, "published_time": published_time, "text": text}
    except Exception:
        print(f"Error parsing {url}")
        return None

def is_recent(article):
    if not article or not article.get("published_time"):
        return False
    try:
        return datetime.fromisoformat(article["published_time"]) >= CUTOFF_DATE
    except:
        return False

async def main():
    links = pd.read_csv("data/all_links.csv")
    base_link = "https://decrypt.co"
    links.link = links.link.apply(lambda x: base_link + x)
    links.links = links.link
    with ThreadPoolExecutor(max_workers=60) as executor:
        parsed = list(executor.map(parse_article, links.link))
    parsed = [article for article in parsed if article]
    df = pd.DataFrame(parsed)
    df.to_csv("articles.csv", index=False, encoding="utf-8")
    print(f"Saved {len(df)} articles to articles.csv")

if __name__ == "__main__":
    asyncio.run(main())