import asyncio
import pandas as pd
import trafilatura
from dateutil import parser as dateparser
from datetime import datetime

# --- SETTINGS ---
USER_AGENTS = [
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/140.0.0.0 Safari/537.36"
]
MIN_TEXT_LEN = 300
CUTOFF_DATE = datetime(2023, 1, 1)

GROUPS = ['', 'editors-picks', 'business', 'artificial-intelligence', 'technology', 
          'nft', 'cryptocurrencies', 'defi','markets', 'opinion', 'decrypt']
MAX_LOAD_MORE = 500
MAIN_URL = "https://decrypt.co/news"
OUTPUT_LINKS = "all_links.csv"
OUTPUT_ARTICLES = "articles.csv"

# --- FUNCTIONS ---
async def collect_links_from_group(page, group):
    url = f"{MAIN_URL}/{group}" if group else MAIN_URL
    await page.goto(url)
    links = set()
    load_more_attempts = 0
    max_attempts = MAX_LOAD_MORE

    while load_more_attempts < max_attempts:
        # Собираем ссылки на странице
        anchors = await page.query_selector_all("a[href]")
        for a in anchors:
            href = await a.get_attribute("href")
            if href:
                links.add(href)

        # Пытаемся найти кнопку Load More
        button = await page.query_selector("//button[.//span[contains(text(), 'Load More')]]")
        if button:
            try:
                await button.scroll_into_view_if_needed()
                await button.click()
                await page.wait_for_timeout(2000)  # ждем подгрузки
                load_more_attempts += 1
                print(f"{group or 'main'}: Load More clicked {load_more_attempts} times")
            except Exception as e:
                print(f"Error clicking Load More: {e}")
                break
        else:
            # кнопки нет — больше не грузим
            break

    print(f"{group or 'main'}: collected {len(links)} links")
    return links

def parse_article(url):
    try:
        downloaded = trafilatura.fetch_url(url)
        if not downloaded:
            return None
        md = trafilatura.extract_metadata(downloaded)
        text = trafilatura.extract(downloaded)
        if not text or len(text) < MIN_TEXT_LEN:
            return None
        title = getattr(md, "title", None) if md else None
        meta_date = getattr(md, "date", None) if md else None
        date_iso = None
        if meta_date:
            try:
                date_iso = dateparser.parse(meta_date).isoformat()
            except:
                pass
        if not date_iso or datetime.fromisoformat(date_iso) < CUTOFF_DATE:
            return None
        return {"url": url, "title": title, "date": date_iso, "text": text}
    except:
        return None

async def main():
    all_links = set()
    import random
    from playwright.async_api import async_playwright
    
    async with async_playwright() as pw:
        browser = await pw.chromium.launch(headless=True)
        context = await browser.new_context(user_agent=random.choice(USER_AGENTS))
        pages = [await context.new_page() for _ in GROUPS]
        tasks = [collect_links_from_group(page, group) for page, group in zip(pages, GROUPS)]
        results = await asyncio.gather(*tasks)
        for links in results:
            all_links.update(links)
        await browser.close()
    
    print(f"Collected {len(all_links)} unique raw links")
    pd.DataFrame({"link": list(all_links)}).to_csv(OUTPUT_LINKS, index=False)
    
    # parse articles (можно параллельно через ThreadPoolExecutor)
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=20) as executor:
        parsed = list(executor.map(parse_article, all_links))
    
    # удалить None
    parsed = [p for p in parsed if p]
    
    df = pd.DataFrame(parsed)
    df.to_csv(OUTPUT_ARTICLES, index=False, encoding="utf-8")
    print(f"Saved {len(df)} articles to {OUTPUT_ARTICLES}")

if __name__ == "__main__":
    asyncio.run(main())
