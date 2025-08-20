import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from typing import Dict, Any
from geo_bench_config import MODEL_NAME, CRAWL_DELAY
from meta_extractor import MetadataExtractor
from geo_hypothesis_analyzer import KOGEOHypothesisAnalyzer
import time

class SemanticAnalyzer:
    def __init__(self):
        self.model = SentenceTransformer(MODEL_NAME)
        self.extractor = MetadataExtractor()
        self.geo_analyzer = KOGEOHypothesisAnalyzer()

    def calc_similarity(self, query: str, text: str) -> float:
        if not query or not text:
            return 0.0
        emb = self.model.encode([query, text])
        return float(cosine_similarity([emb[0]], [emb[1]]))

    def analyze_pair(self, query: str, url: str) -> Dict[str, Any]:
        meta = self.extractor.extract(url)
        sims = {
            'sim_title': self.calc_similarity(query, meta['title']),
            'sim_meta': self.calc_similarity(query, meta['meta_description']),
            'sim_og_title': self.calc_similarity(query, meta['og_title']),
            'sim_og_desc': self.calc_similarity(query, meta['og_description']),
            'sim_body': self.calc_similarity(query, meta.get('body_text',''))
        }
        # 본문 텍스트 기반 GEO 지표 계산
        body = meta.get('body_text','')
        if body:
            geo = self.geo_analyzer.analyze_all_metrics(body, query)
            for name, vals in geo.items():
                for k,v in vals.items():
                    sims[f'geo_{name}_{k}'] = v

        # composite_sim 계산 (예시 가중치)
        weights = {'sim_title':0.3,'sim_meta':0.2,'sim_body':0.3,'sim_og_title':0.1,'sim_og_desc':0.1}
        sims['composite_sim'] = sum(sims[k]*weights[k] for k in weights)

        return {**meta, **sims}
