# meta_extractor.py

import json
import requests
from bs4 import BeautifulSoup
from urllib.parse import urlparse
from typing import Dict, Any

from geo_bench_config import CRAWL_DELAY
import time

class MetadataExtractor:
    """웹페이지 메타데이터 및 구조화 데이터 추출"""
    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0'
        })

    def extract(self, url: str) -> Dict[str, Any]:
        metadata = {
            'title': '',
            'meta_description': '',
            'h1_tags': [],
            'json_ld': [],
            'og_title': '',
            'og_description': '',
            'canonical_url': '',
            'lang': '',
            'content_length': 0,
            'body_text': '',       # 본문 텍스트
            'has_schema': False,
            'schema_types': [],
            'error': None,
            'domain': urlparse(url).netloc
        }
        try:
            response = self.session.get(url, timeout=10)
            response.raise_for_status()
            soup = BeautifulSoup(response.content, 'html.parser')

            # title, meta description
            if soup.title:
                metadata['title'] = soup.title.get_text().strip()
            md = soup.find('meta', attrs={'name':'description'})
            if md:
                metadata['meta_description'] = md.get('content','').strip()

            # h1 tags
            metadata['h1_tags'] = [h.get_text().strip() for h in soup.find_all('h1')]

            # Open Graph
            ogt = soup.find('meta', property='og:title')
            if ogt: metadata['og_title'] = ogt.get('content','').strip()
            ogd = soup.find('meta', property='og:description')
            if ogd: metadata['og_description'] = ogd.get('content','').strip()

            # canonical
            canon = soup.find('link', rel='canonical')
            if canon: metadata['canonical_url'] = canon.get('href','')

            # lang
            html = soup.find('html')
            if html and html.has_attr('lang'):
                metadata['lang'] = html['lang']

            # JSON-LD schema
            for script in soup.find_all('script', type='application/ld+json'):
                try:
                    data = json.loads(script.string)
                    metadata['json_ld'].append(data)
                    metadata['has_schema'] = True
                    # schema type
                    if isinstance(data, dict):
                        t = data.get('@type','')
                        if t: metadata['schema_types'].append(t)
                    elif isinstance(data, list):
                        for item in data:
                            if '@type' in item:
                                metadata['schema_types'].append(item['@type'])
                except Exception:
                    continue

            # body length
            body = soup.find('body')

            if body:
                text = body.get_text(separator=' ', strip=True)
                metadata['body_text'] = text
                metadata['content_length'] = len(text)
                
            time.sleep(CRAWL_DELAY)

        except Exception as e:
            metadata['error'] = str(e)

        return metadata
