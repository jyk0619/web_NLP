# crawl_and_prepare.py

import re
import json
import csv
import time
import random
from datetime import datetime
from bs4 import BeautifulSoup

from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.chrome.service import Service
from webdriver_manager.chrome import ChromeDriverManager

import undetected_chromedriver as uc
import os


def _fetch_standard(url: str, wait_min=2, wait_max=4) -> str:
    """일반 headless Chrome 크롤러"""
    options = Options()
    options.add_argument("--headless")
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")
    driver = webdriver.Chrome(service=Service(ChromeDriverManager().install()), options=options)
    try:
        driver.get(url)
        time.sleep(random.uniform(wait_min, wait_max))
        driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
        time.sleep(1)
        return driver.page_source
    finally:
        driver.quit()


def _fetch_stealth(url: str, wait_min=5, wait_max=8) -> str:
    """undetected-chromedriver를 이용한 stealth 크롤러"""
    opts = uc.ChromeOptions()
    opts.add_argument("--no-sandbox")
    opts.add_argument("--disable-dev-shm-usage")
    opts.add_argument("--disable-blink-features=AutomationControlled")
    opts.add_argument(
        "user-agent=Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/116.0.0.0 Safari/537.36"
    )
    driver = uc.Chrome(options=opts)
    # webdriver 속성 우회
    driver.execute_cdp_cmd("Page.addScriptToEvaluateOnNewDocument", {
        "source": """
            Object.defineProperty(navigator, 'webdriver', {get: () => false});
            window.chrome = { runtime: {} };
            Object.defineProperty(navigator, 'plugins', { get: () => [1,2,3,4,5] });
            Object.defineProperty(navigator, 'languages', { get: () => ['en-US','en'] });
        """
    })
    try:
        driver.get(url)
        time.sleep(random.uniform(wait_min, wait_max))
        driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
        time.sleep(1)
        return driver.page_source
    finally:
        try:
            driver.quit()
        except:
            pass


def crawl_website(url: str) -> str:
    """일반 크롤링 시도 → 차단되면 stealth 모드로 재시도"""
    html = _fetch_standard(url)
    soup = BeautifulSoup(html, "html.parser")
    title = (soup.find("title") or soup.new_tag("")).get_text(strip=True)
    # 차단 감지: 타이틀이나 본문 키워드에 'Access to this page has been denied' 포함 시
    if "Access to this page has been denied" in title or "로봇" in html:
        print("⚠️ 일반 크롤러 차단 감지 - Stealth 모드로 재시도")
        html = _fetch_stealth(url)
    return html


def prepare_and_clean(raw_html: str, url: str) -> dict:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    soup = BeautifulSoup(raw_html, "lxml")
    urlname = url.rstrip("/").split("/")[-1]
    os.makedirs(f"./data/{urlname}", exist_ok=True)

    # 1) HTML 저장
    with open(f"./data/{urlname}/{urlname}_record.html", "w", encoding="utf-8") as f:
        f.write(raw_html)

    # 2) 메타데이터 및 텍스트 정제
    title = (soup.find("title") or soup.new_tag("")).get_text(strip=True)
    for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
        tag.decompose()
    raw_text = soup.get_text(separator=" ", strip=True)
    clean_text = re.sub(r"\s+", " ", raw_text)

    record = {
        "url": url,
        "timestamp": ts,
        "title": title,
        "raw_text": raw_text,
        "clean_text": clean_text,
        "word_count": len(clean_text.split())
    }

    # 3) JSON/CSV 저장
    with open(f"./data/{urlname}/data_record.json", "w", encoding="utf-8") as jf:
        json.dump(record, jf, ensure_ascii=False, indent=2)
    with open(f"./data/{urlname}/data_record.csv", "w", newline="", encoding="utf-8-sig") as cf:
        writer = csv.DictWriter(cf, fieldnames=record.keys())
        writer.writeheader()
        writer.writerow(record)

    return record
