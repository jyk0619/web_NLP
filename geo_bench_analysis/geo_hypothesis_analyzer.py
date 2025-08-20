import re
import numpy as np
from collections import Counter
from typing import Dict, Any
from konlpy.tag import Okt

class KOGEOHypothesisAnalyzer:
    """한국어 GEO 가설의 주요 지표 측정 도구"""

    def __init__(self):
        self.tokenizer = Okt()

    def analyze_authoritativeness(self, text: str) -> Dict[str, float]:
        patterns = [
            r'연구에 따르면', r'실험 결과', r'전문가[들]?은',
            r'입증된', r'확인된', r'데이터에 따르면'
        ]
        count = sum(len(re.findall(p, text)) for p in patterns)
        words = len(text.split())
        return {
            'authoritative_score': count / max(words,1) * 100,
            'authoritative_count': count
        }

    def analyze_statistics(self, text: str) -> Dict[str, float]:
        patterns = [
            r'\d+%','\d+,\d+','\d+\.?\d*','\d{4}년',
            r'평균\s*\d+','총\s*\d+'
        ]
        count = sum(len(re.findall(p, text)) for p in patterns)
        words = len(text.split())
        return {
            'statistics_score': count / max(words,1) * 100,
            'statistics_count': count
        }

    def analyze_keyword_density(self, text: str, query: str) -> Dict[str, float]:
        q_words = query.split()
        words = text.split()
        total = sum(text.count(q) for q in q_words)
        return {
            'keyword_density': total / max(len(words),1) * 100,
            'keyword_matches': total
        }

    def analyze_source_citations(self, text: str) -> Dict[str, float]:
        patterns = [r'\[\d+\]', r'출처[:]? ', r'©', r'http[s]?://']
        count = sum(len(re.findall(p, text)) for p in patterns)
        words = len(text.split())
        return {
            'citation_score': count / max(words,1) * 100,
            'citation_count': count
        }

    def analyze_quotations(self, text: str) -> Dict[str, float]:
        patterns = [r'“[^”]{5,}”', r'"[^"]{5,}"', r'‘[^’]{5,}’']
        count = sum(len(re.findall(p, text)) for p in patterns)
        words = len(text.split())
        return {
            'quotation_score': count / max(words,1) * 100,
            'quotation_count': count
        }

    def analyze_readability(self, text: str) -> Dict[str, float]:
        # 한글: 문장당 어절 수, 어절당 음절 수
        sents = [s for s in re.split(r'[.?!]\s*', text) if s]
        eojeol_counts = [len(sent.split()) for sent in sents]
        syllable_counts = [len(e) for e in text.replace(' ','')]
        return {
            'avg_eojeol_per_sentence': np.mean(eojeol_counts) if eojeol_counts else 0,
            'avg_jamo_per_eojeol': np.mean(syllable_counts)/max(np.mean(eojeol_counts),1)
        }

    def analyze_fluency(self, text: str) -> Dict[str, float]:
        # 한국어 문장 부호 연속 점검
        issues=0
        for punct in ['..','!!','??']:
            issues += text.count(punct)
        sents = [s for s in re.split(r'[.?!]\s*', text) if s]
        score = max(0,100 - issues/ max(len(sents),1)*100)
        return {'fluency_score': score, 'fluency_issues': issues}

    def analyze_unique_words(self, text: str) -> Dict[str, float]:
        tokens = self.tokenizer.nouns(text)
        total = len(tokens)
        unique = len(set(tokens))
        ttr = unique/ max(total,1)
        long_words = [t for t in tokens if len(t)>=4]
        return {
            'type_token_ratio': ttr,
            'unique_word_ratio': unique/ max(total,1)*100,
            'rare_word_ratio': len(long_words)/ max(total,1)*100,
            'vocabulary_size': unique
        }

    def analyze_technical_terms(self, text: str) -> Dict[str, float]:
        tech = ['인공지능','머신러닝','딥러닝','빅데이터','클라우드']
        count = sum(text.count(t) for t in tech)
        words = len(text.split())
        return {
            'technical_score': count/ max(words,1)*100,
            'technical_count': count
        }

    def analyze_all_metrics(self, text: str, query: str="") -> Dict[str, Any]:
        return {
            'authoritativeness': self.analyze_authoritativeness(text),
            'statistics': self.analyze_statistics(text),
            'keyword_density': self.analyze_keyword_density(text, query),
            'source_citations': self.analyze_source_citations(text),
            'quotations': self.analyze_quotations(text),
            'readability': self.analyze_readability(text),
            'fluency': self.analyze_fluency(text),
            'unique_words': self.analyze_unique_words(text),
            'technical_terms': self.analyze_technical_terms(text)
        }
