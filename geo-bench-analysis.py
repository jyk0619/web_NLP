# GEO-Bench 데이터 분석을 위한 완전한 코드


import json
import pandas as pd
import requests
from bs4 import BeautifulSoup
from datasets import load_dataset
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import time
import re
from urllib.parse import urljoin, urlparse
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional, Tuple
import warnings
warnings.filterwarnings('ignore')

class GEOBenchAnalyzer:
    def __init__(self):
        """GEO-Bench 데이터 분석을 위한 클래스 초기화"""
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        self.results = []
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        })
        
    def load_geo_bench_data(self, sample_size: Optional[int] = None) -> pd.DataFrame:
        """GEO-Bench 데이터셋 로드"""
        print("GEO-Bench 데이터셋 로딩 중...")
        dataset = load_dataset("GEO-Optim/geo-bench")
        df = pd.DataFrame(dataset['train'])
        
        if sample_size:
            df = df.sample(n=min(sample_size, len(df)), random_state=42)
            
        print(f"로드된 데이터: {len(df)}개 쿼리")
        return df
    
    def extract_metadata(self, url: str) -> Dict:
        """웹페이지에서 메타데이터 추출"""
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
            'has_schema': False,
            'schema_types': [],
            'error': None
        }
        
        try:
            response = self.session.get(url, timeout=10)
            response.raise_for_status()
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Title 추출
            if soup.title:
                metadata['title'] = soup.title.get_text().strip()
            
            # Meta description 추출
            meta_desc = soup.find('meta', attrs={'name': 'description'})
            if meta_desc:
                metadata['meta_description'] = meta_desc.get('content', '').strip()
            
            # H1 태그들 추출
            h1_tags = soup.find_all('h1')
            metadata['h1_tags'] = [h1.get_text().strip() for h1 in h1_tags]
            
            # Open Graph 메타 태그
            og_title = soup.find('meta', property='og:title')
            if og_title:
                metadata['og_title'] = og_title.get('content', '').strip()
                
            og_desc = soup.find('meta', property='og:description')
            if og_desc:
                metadata['og_description'] = og_desc.get('content', '').strip()
            
            # Canonical URL
            canonical = soup.find('link', rel='canonical')
            if canonical:
                metadata['canonical_url'] = canonical.get('href', '')
            
            # Language
            html_tag = soup.find('html')
            if html_tag:
                metadata['lang'] = html_tag.get('lang', '')
            
            # JSON-LD 구조화 데이터 추출
            json_ld_scripts = soup.find_all('script', type='application/ld+json')
            for script in json_ld_scripts:
                try:
                    if script.string:
                        ld_data = json.loads(script.string)
                        metadata['json_ld'].append(ld_data)
                        metadata['has_schema'] = True
                        
                        # 스키마 타입 추출
                        if isinstance(ld_data, dict):
                            schema_type = ld_data.get('@type', '')
                            if schema_type:
                                metadata['schema_types'].append(schema_type)
                        elif isinstance(ld_data, list):
                            for item in ld_data:
                                if isinstance(item, dict):
                                    schema_type = item.get('@type', '')
                                    if schema_type:
                                        metadata['schema_types'].append(schema_type)
                except json.JSONDecodeError:
                    continue
            
            # 콘텐츠 길이 (대략적)
            body = soup.find('body')
            if body:
                metadata['content_length'] = len(body.get_text())
                
        except Exception as e:
            metadata['error'] = str(e)
            
        return metadata
    
    def calculate_similarity(self, query: str, text: str) -> float:
        """두 텍스트 간의 의미적 유사도 계산"""
        if not text or not query:
            return 0.0
        
        try:
            embeddings = self.model.encode([query, text])
            similarity = cosine_similarity([embeddings[0]], [embeddings[1]])[0][0]
            return float(similarity)
        except:
            return 0.0
    
    def analyze_query_source_pair(self, query: str, source: Dict) -> Dict:
        """쿼리-소스 쌍에 대한 상세 분석"""
        url = source.get('url', '')
        if not url:
            return {}
        
        print(f"분석 중: {url[:50]}...")
        
        # 메타데이터 추출
        metadata = self.extract_metadata(url)
        
        # 유사도 계산
        similarities = {
            'query_title_similarity': self.calculate_similarity(query, metadata['title']),
            'query_meta_similarity': self.calculate_similarity(query, metadata['meta_description']),
            'query_h1_similarity': 0.0,
            'query_og_title_similarity': self.calculate_similarity(query, metadata['og_title']),
            'query_og_desc_similarity': self.calculate_similarity(query, metadata['og_description'])
        }
        
        # H1 태그들과의 평균 유사도
        if metadata['h1_tags']:
            h1_similarities = [self.calculate_similarity(query, h1) for h1 in metadata['h1_tags']]
            similarities['query_h1_similarity'] = np.mean(h1_similarities)
        
        # JSON-LD 텍스트와의 유사도
        json_ld_text = ''
        for ld in metadata['json_ld']:
            if isinstance(ld, dict):
                # 주요 텍스트 필드들 추출
                for key in ['name', 'description', 'headline', 'text', 'about']:
                    if key in ld:
                        json_ld_text += str(ld[key]) + ' '
        
        similarities['query_jsonld_similarity'] = self.calculate_similarity(query, json_ld_text)
        
        # 종합 유사도 점수 (가중 평균)
        weights = {
            'query_title_similarity': 0.3,
            'query_meta_similarity': 0.25,
            'query_h1_similarity': 0.15,
            'query_og_title_similarity': 0.1,
            'query_og_desc_similarity': 0.1,
            'query_jsonld_similarity': 0.1
        }
        
        composite_score = sum(similarities[key] * weights[key] for key in weights.keys())
        similarities['composite_similarity'] = composite_score
        
        # 결과 통합
        result = {
            'query': query,
            'url': url,
            'domain': urlparse(url).netloc,
            **metadata,
            **similarities,
            'title_length': len(metadata['title']),
            'meta_desc_length': len(metadata['meta_description']),
            'num_h1_tags': len(metadata['h1_tags']),
            'num_schema_types': len(set(metadata['schema_types']))
        }
        
        return result
    
    def process_dataset(self, df: pd.DataFrame, max_samples: int = 100) -> pd.DataFrame:
        """전체 데이터셋 처리"""
        results = []
        processed = 0
        
        for idx, row in tqdm(df.iterrows(), total=len(df), desc="데이터 처리 중"):
            if processed >= max_samples:
                break
                
            query = row['query']
            sources = row['sources']
            
            for source in sources:
                try:
                    result = self.analyze_query_source_pair(query, source)
                    if result:
                        results.append(result)
                        processed += 1
                        
                    # 요청 간 딜레이 (서버 부하 방지)
                    time.sleep(0.5)
                    
                except Exception as e:
                    print(f"에러 발생: {e}")
                    continue
        
        return pd.DataFrame(results)
    
    def analyze_patterns(self, results_df: pd.DataFrame) -> Dict:
        """AI 선호 패턴 분석"""
        print("\n=== AI 선호 패턴 분석 ===")
        
        analysis = {}
        
        # 1. 유사도 점수 분포 분석
        similarity_cols = [col for col in results_df.columns if 'similarity' in col]
        analysis['similarity_stats'] = results_df[similarity_cols].describe()
        
        # 2. 높은 유사도 vs 낮은 유사도 그룹 비교
        high_similarity = results_df[results_df['composite_similarity'] > results_df['composite_similarity'].quantile(0.75)]
        low_similarity = results_df[results_df['composite_similarity'] < results_df['composite_similarity'].quantile(0.25)]
        
        analysis['high_vs_low_comparison'] = {
            'high_similarity_group': {
                'avg_title_length': high_similarity['title_length'].mean(),
                'avg_meta_length': high_similarity['meta_desc_length'].mean(),
                'schema_usage_rate': high_similarity['has_schema'].mean(),
                'avg_num_h1_tags': high_similarity['num_h1_tags'].mean()
            },
            'low_similarity_group': {
                'avg_title_length': low_similarity['title_length'].mean(),
                'avg_meta_length': low_similarity['meta_desc_length'].mean(),
                'schema_usage_rate': low_similarity['has_schema'].mean(),
                'avg_num_h1_tags': low_similarity['num_h1_tags'].mean()
            }
        }
        
        # 3. 스키마 타입별 분석
        schema_types = []
        for types_list in results_df['schema_types']:
            schema_types.extend(types_list)
        
        from collections import Counter
        analysis['popular_schema_types'] = Counter(schema_types).most_common(10)
        
        # 4. 도메인별 평균 유사도
        domain_similarity = results_df.groupby('domain')['composite_similarity'].agg(['mean', 'count']).sort_values('mean', ascending=False)
        analysis['top_domains'] = domain_similarity.head(10)
        
        return analysis
    
    def generate_visualizations(self, results_df: pd.DataFrame):
        """시각화 생성"""
        plt.style.use('seaborn-v0_8')
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. 유사도 점수 분포
        axes[0, 0].hist(results_df['composite_similarity'], bins=30, alpha=0.7, color='skyblue')
        axes[0, 0].set_title('Composite Similarity Score Distribution')
        axes[0, 0].set_xlabel('Similarity Score')
        axes[0, 0].set_ylabel('Frequency')
        
        # 2. Title vs Meta Description 유사도 산점도
        axes[0, 1].scatter(results_df['query_title_similarity'], 
                          results_df['query_meta_similarity'], 
                          alpha=0.6, color='coral')
        axes[0, 1].set_title('Title vs Meta Description Similarity')
        axes[0, 1].set_xlabel('Query-Title Similarity')
        axes[0, 1].set_ylabel('Query-Meta Similarity')
        
        # 3. 스키마 사용 여부별 유사도 비교
        schema_yes = results_df[results_df['has_schema']]['composite_similarity']
        schema_no = results_df[~results_df['has_schema']]['composite_similarity']
        
        axes[1, 0].boxplot([schema_yes.dropna(), schema_no.dropna()], 
                          labels=['With Schema', 'Without Schema'])
        axes[1, 0].set_title('Similarity by Schema Usage')
        axes[1, 0].set_ylabel('Composite Similarity')
        
        # 4. Title 길이 vs 유사도
        axes[1, 1].scatter(results_df['title_length'], 
                          results_df['query_title_similarity'], 
                          alpha=0.6, color='lightgreen')
        axes[1, 1].set_title('Title Length vs Title Similarity')
        axes[1, 1].set_xlabel('Title Length (characters)')
        axes[1, 1].set_ylabel('Query-Title Similarity')
        
        plt.tight_layout()
        plt.savefig('geo_analysis_results.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def save_results(self, results_df: pd.DataFrame, analysis: Dict, filename: str = 'geo_analysis'):
        """결과 저장"""
        # CSV로 상세 결과 저장
        results_df.to_csv(f'{filename}_detailed.csv', index=False, encoding='utf-8')
        
        # 분석 결과를 JSON으로 저장
        with open(f'{filename}_summary.json', 'w', encoding='utf-8') as f:
            # DataFrame을 JSON serializable하게 변환
            serializable_analysis = {}
            for key, value in analysis.items():
                if isinstance(value, pd.DataFrame):
                    serializable_analysis[key] = value.to_dict()
                else:
                    serializable_analysis[key] = value
            json.dump(serializable_analysis, f, indent=2, ensure_ascii=False)
        
        print(f"결과가 {filename}_detailed.csv와 {filename}_summary.json에 저장되었습니다.")

def main():
    """메인 실행 함수"""
    analyzer = GEOBenchAnalyzer()
    
    # 1. 데이터 로드 (샘플링)
    df = analyzer.load_geo_bench_data(sample_size=50)  # 테스트용으로 50개만
    
    # 2. 데이터 처리
    print("\n데이터 처리 시작...")
    results_df = analyzer.process_dataset(df, max_samples=100)
    
    if len(results_df) == 0:
        print("처리된 데이터가 없습니다.")
        return
    
    print(f"\n총 {len(results_df)}개의 쿼리-소스 쌍이 분석되었습니다.")
    
    # 3. 패턴 분석
    analysis = analyzer.analyze_patterns(results_df)
    
    # 4. 결과 출력
    print("\n=== 분석 결과 요약 ===")
    print("\n1. 유사도 통계:")
    print(analysis['similarity_stats'][['mean', 'std', 'min', 'max']])
    
    print("\n2. 높은 유사도 vs 낮은 유사도 그룹 비교:")
    for group, stats in analysis['high_vs_low_comparison'].items():
        print(f"\n{group}:")
        for metric, value in stats.items():
            print(f"  {metric}: {value:.3f}")
    
    print("\n3. 인기 스키마 타입:")
    for schema_type, count in analysis['popular_schema_types']:
        print(f"  {schema_type}: {count}회")
    
    print("\n4. 상위 도메인 (평균 유사도별):")
    print(analysis['top_domains'])
    
    # 5. 시각화
    analyzer.generate_visualizations(results_df)
    
    # 6. 결과 저장
    analyzer.save_results(results_df, analysis)
    
    return results_df, analysis

if __name__ == "__main__":
    results_df, analysis = main()


## 3. 추가 분석 함수들

def advanced_analysis(results_df: pd.DataFrame):
    """고급 분석 함수들"""
    
    # 1. 상관관계 분석
    def correlation_analysis():
        similarity_cols = [col for col in results_df.columns if 'similarity' in col]
        feature_cols = ['title_length', 'meta_desc_length', 'content_length', 'num_h1_tags', 'num_schema_types']
        
        corr_matrix = results_df[similarity_cols + feature_cols].corr()
        
        plt.figure(figsize=(12, 8))
        sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0)
        plt.title('Feature Correlation Matrix')
        plt.tight_layout()
        plt.savefig('correlation_matrix.png', dpi=300)
        plt.show()
        
        return corr_matrix
    
    # 2. 최적 길이 분석
    def optimal_length_analysis():
        # Title 길이별 유사도 분석
        title_bins = pd.cut(results_df['title_length'], bins=5)
        title_similarity_by_length = results_df.groupby(title_bins)['query_title_similarity'].mean()
        
        # Meta description 길이별 유사도 분석
        meta_bins = pd.cut(results_df['meta_desc_length'], bins=5)
        meta_similarity_by_length = results_df.groupby(meta_bins)['query_meta_similarity'].mean()
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        title_similarity_by_length.plot(kind='bar', ax=ax1, color='skyblue')
        ax1.set_title('Title Length vs Similarity')
        ax1.set_xlabel('Title Length Range')
        ax1.set_ylabel('Average Similarity')
        ax1.tick_params(axis='x', rotation=45)
        
        meta_similarity_by_length.plot(kind='bar', ax=ax2, color='lightcoral')
        ax2.set_title('Meta Description Length vs Similarity')
        ax2.set_xlabel('Meta Description Length Range')
        ax2.set_ylabel('Average Similarity')
        ax2.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig('optimal_length_analysis.png', dpi=300)
        plt.show()
        
        return title_similarity_by_length, meta_similarity_by_length
    
    # 3. 키워드 분석
    def keyword_analysis():
        # 높은 유사도를 가진 title들의 공통 키워드 추출
        high_similarity_titles = results_df[
            results_df['query_title_similarity'] > results_df['query_title_similarity'].quantile(0.8)
        ]['title'].tolist()
        
        # 간단한 키워드 빈도 분석
        from collections import Counter
        import re
        
        all_words = []
        for title in high_similarity_titles:
            words = re.findall(r'\b\w+\b', title.lower())
            all_words.extend([word for word in words if len(word) > 3])
        
        common_keywords = Counter(all_words).most_common(20)
        
        # 시각화
        keywords, counts = zip(*common_keywords)
        plt.figure(figsize=(12, 6))
        plt.bar(keywords, counts, color='lightgreen')
        plt.title('Most Common Keywords in High-Similarity Titles')
        plt.xlabel('Keywords')
        plt.ylabel('Frequency')
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig('keyword_analysis.png', dpi=300)
        plt.show()
        
        return common_keywords
    
    # 실행
    print("상관관계 분석 실행 중...")
    corr_matrix = correlation_analysis()
    
    print("최적 길이 분석 실행 중...")
    title_analysis, meta_analysis = optimal_length_analysis()
    
    print("키워드 분석 실행 중...")
    keywords = keyword_analysis()
    
    return {
        'correlation_matrix': corr_matrix,
        'title_length_analysis': title_analysis,
        'meta_length_analysis': meta_analysis,
        'common_keywords': keywords
    }

# 실행 예시
# advanced_results = advanced_analysis(results_df)


## 4. 실행 방법


# 1. 기본 분석 실행
if __name__ == "__main__":
    # 메인 분석 실행
    results_df, analysis = main()
    
    # 고급 분석 실행 (옵션)
    if len(results_df) > 0:
        advanced_results = advanced_analysis(results_df)
        
        # 최종 인사이트 출력
        print("\n=== 최종 인사이트 ===")
        print("1. AI가 선호하는 페이지 특징:")
        
        high_sim = analysis['high_vs_low_comparison']['high_similarity_group']
        low_sim = analysis['high_vs_low_comparison']['low_similarity_group']
        
        print(f"   - 최적 Title 길이: {high_sim['avg_title_length']:.0f}자")
        print(f"   - 최적 Meta Description 길이: {high_sim['avg_meta_length']:.0f}자")
        print(f"   - 스키마 사용률: {high_sim['schema_usage_rate']:.1%}")
        print(f"   - 평균 H1 태그 수: {high_sim['avg_num_h1_tags']:.1f}개")
