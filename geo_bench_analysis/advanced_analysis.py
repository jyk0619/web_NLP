# advanced_analysis.py

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from collections import Counter
import json
from typing import Dict, Any, List
from konlpy.tag import Mecab,Okt
from wordcloud import WordCloud
from geo_bench_config import VISUAL_OUTPUT
from geo_bench_utils import setup_logger

def flatten_schema_types(schema_field):
    """schema_types 내 list/str/nested list를 모두 1차원 list[str]로 평탄화"""
    result = []
    try:
        # 문자열 형태의 python list라면 eval로 파싱 (주의: 신뢰된 데이터 한정!)
        if isinstance(schema_field, str):
            try:
                val = eval(schema_field)
            except Exception:
                val = schema_field
        else:
            val = schema_field

        if isinstance(val, list):
            for v in val:
                # 재귀 flatten
                result.extend(flatten_schema_types(v))
        elif isinstance(val, dict):
            # dict면 @type 키값 배출
            t = val.get('@type')
            if isinstance(t, list):
                result.extend(flatten_schema_types(t))
            elif t:
                result.append(str(t))
        elif val:
            result.append(str(val))
        # None, NaN이면 아무것도 안 넣음
    except Exception:
        pass
    return result

class AdvancedAnalyzer:
    """고급 분석 및 인사이트 생성"""
    
    def __init__(self):
        self.logger = setup_logger(__name__)
        plt.rcParams['font.family'] = ['DejaVu Sans', 'Malgun Gothic', 'AppleGothic']
        plt.rcParams['axes.unicode_minus'] = False

    def analyze_similarity_distribution(self, df: pd.DataFrame) -> Dict[str, Any]:
        """유사도 분포 분석"""
        sim_columns = [col for col in df.columns if col.startswith('sim_')]
        
        analysis = {}
        for col in sim_columns:
            values = df[col].dropna()
            analysis[col] = {
                'mean': float(values.mean()),
                'std': float(values.std()),
                'median': float(values.median()),
                'min': float(values.min()),
                'max': float(values.max()),
                'q25': float(values.quantile(0.25)),
                'q75': float(values.quantile(0.75))
            }
        
        return analysis

    def analyze_optimal_lengths(self, df: pd.DataFrame) -> Dict[str, Any]:
        """최적 길이 분석"""
        df = df.copy()
        df['title_length'] = df['title'].str.len()
        df['meta_length'] = df['meta_description'].str.len()
        df['h1_count'] = df['h1_tags'].apply(lambda x: len(eval(x)) if isinstance(x, str) and x.startswith('[') else 0)
        
        # 높은 유사도 그룹 (상위 25%)
        high_sim_threshold = df['composite_sim'].quantile(0.75)
        high_sim_group = df[df['composite_sim'] >= high_sim_threshold]
        low_sim_group = df[df['composite_sim'] < high_sim_threshold]
        
        analysis = {
            'high_similarity_group': {
                'avg_title_length': float(high_sim_group['title_length'].mean()),
                'avg_meta_length': float(high_sim_group['meta_length'].mean()),
                'avg_h1_count': float(high_sim_group['h1_count'].mean()),
                'avg_content_length': float(high_sim_group['content_length'].mean()),
                'schema_usage_rate': float(high_sim_group['has_schema'].mean())
            },
            'low_similarity_group': {
                'avg_title_length': float(low_sim_group['title_length'].mean()),
                'avg_meta_length': float(low_sim_group['meta_length'].mean()),
                'avg_h1_count': float(low_sim_group['h1_count'].mean()),
                'avg_content_length': float(low_sim_group['content_length'].mean()),
                'schema_usage_rate': float(low_sim_group['has_schema'].mean())
            }
        }
        
        return analysis
    
    def analyze_schema_impact(self, df):
        """스키마 사용 효과 분석"""
        schema_group = df[df['has_schema'] == True]
        no_schema_group = df[df['has_schema'] == False]
        
        if len(schema_group) == 0 or len(no_schema_group) == 0:
            return {'error': 'Insufficient data for schema analysis'}
        
        t_stat, p_value = stats.ttest_ind(
            schema_group['composite_sim'], 
            no_schema_group['composite_sim']
        )

        # 수정된 부분: 모든 row에 대해 flatten 후 합치기
        schema_types = []
        for idx, row in df.iterrows():
            flat_types = flatten_schema_types(row.get('schema_types'))  # 이제 에러 없음
            schema_types.extend(flat_types)
        schema_counter = Counter(schema_types)

        analysis = {
            'schema_vs_no_schema': {
                'with_schema_avg_sim': float(schema_group['composite_sim'].mean()),
                'without_schema_avg_sim': float(no_schema_group['composite_sim'].mean()),
                't_statistic': float(t_stat),
                'p_value': float(p_value),
                'significant': p_value < 0.05
            },
            'popular_schema_types': dict(schema_counter.most_common(10))
        }
        
        return analysis

    def analyze_domain_performance(self, df: pd.DataFrame) -> Dict[str, Any]:
        """도메인별 성능 분석"""
        domain_stats = df.groupby('domain')['composite_sim'].agg([
            'count', 'mean', 'std', 'median'
        ]).round(3)
        
        # 최소 3개 이상의 샘플이 있는 도메인만
        domain_stats = domain_stats[domain_stats['count'] >= 3]
        domain_stats = domain_stats.sort_values('mean', ascending=False)
        
        return {
            'top_performing_domains': domain_stats.head(10).to_dict('index'),
            'domain_count': len(domain_stats)
        }

    def generate_insights(self, df: pd.DataFrame) -> Dict[str, Any]:
        """종합 인사이트 생성"""
        self.logger.info("Generating comprehensive insights...")
        
        insights = {
            'overview': {
                'total_analyzed_pairs': len(df),
                'successful_crawls': len(df[df['error'].isna()]),
                'average_composite_similarity': float(df['composite_sim'].mean()),
                'schema_usage_rate': float(df['has_schema'].mean())
            },
            'similarity_analysis': self.analyze_similarity_distribution(df),
            'optimal_lengths': self.analyze_optimal_lengths(df),
            'schema_impact': self.analyze_schema_impact(df),
            'domain_performance': self.analyze_domain_performance(df)
        }
        
        return insights

    def analyze_body_topics(self, df: pd.DataFrame) -> Dict[str, int]:
        # MeCab이 없으면 Okt로 폴백
        try:
            tokenizer = Mecab()
        except Exception:
            tokenizer = Okt()
        all_nouns = []
        for text in df['body_text'].dropna():
            # Okt.morphs 또는 Tagger에 따라 .nouns 사용
            if hasattr(tokenizer, 'nouns'):
                all_nouns.extend(tokenizer.nouns(text))
            else:
                # Okt인 경우 morphs로 명사만 필터
                all_nouns.extend([w for w, t in tokenizer.pos(text) if t == 'Noun'])
        return dict(Counter(all_nouns).most_common(20))


    def create_visualizations(self, df: pd.DataFrame):
        self.logger.info(f"Creating visualizations: {VISUAL_OUTPUT}")
        fig, axes = plt.subplots(3, 3, figsize=(20, 15))
        fig.suptitle('GEO-Bench Analysis with Body Content', fontsize=18)

        # 1. Similarity Distribution
        sim_cols = [c for c in df.columns if c.startswith('sim_')]
        df[sim_cols].boxplot(ax=axes[0,0])
        axes[0,0].set_title('Similarity Distribution')
        axes[0,0].tick_params(axis='x', rotation=45)

        # 2. Composite Similarity
        axes[0,1].hist(df['composite_sim'], bins=20, alpha=0.7)
        axes[0,1].set_title('Composite Similarity Distribution')

        # 3. Schema Impact
        schema_groups = [df[df['has_schema']].composite_sim, df[~df['has_schema']].composite_sim]
        axes[0,2].boxplot(schema_groups, labels=['With Schema','No Schema'])
        axes[0,2].set_title('Schema Usage Impact')

        # 4. Title Length vs Similarity
        df['title_length'] = df['title'].str.len()
        axes[1,0].scatter(df['title_length'], df['composite_sim'], alpha=0.5)
        axes[1,0].set_title('Title Length vs Composite Similarity')

        # 5. Body Length Distribution
        axes[1,1].hist(df['content_length'], bins=30, color='skyblue')
        axes[1,1].set_title('Body Text Length Distribution')

        # 6. Body Keywords WordCloud
        topics = self.analyze_body_topics(df)
        wc = WordCloud(font_path='malgun.ttf', background_color='white', width=600, height=400)
        img = wc.generate_from_frequencies(topics)
        axes[1,2].imshow(img, interpolation='bilinear')
        axes[1,2].axis('off')
        axes[1,2].set_title('Top 20 Body Keywords')

        # 7. Correlation Matrix
        numeric = df.select_dtypes(include=[np.number]).drop(columns=['content_length'])
        corr = numeric.corr()
        sns.heatmap(corr, ax=axes[2,0], cmap='coolwarm', annot=False)
        axes[2,0].set_title('Correlation Matrix')

        # 8. Top Domains
        top_dom = df.groupby('domain')['composite_sim'].mean().nlargest(10)
        top_dom.plot.bar(ax=axes[2,1], color='coral')
        axes[2,1].set_title('Top 10 Domains by Composite Similarity')
        axes[2,1].tick_params(axis='x', rotation=45)

        # 9. Schema Types Frequency
        all_types = []
        for vals in df.get('schema_types', []):
            if isinstance(vals, list):
                # 리스트 내 문자열만 추출
                for v in vals:
                    if isinstance(v, str):
                        all_types.append(v)
                    elif isinstance(v, dict) and '@type' in v:
                        all_types.append(v['@type'])
            elif isinstance(vals, str):
                all_types.append(vals)
        freq = Counter(all_types).most_common(10)
        if freq:
            labels, counts = zip(*freq)
            sns.barplot(x=list(counts), y=list(labels), ax=axes[2,2], palette='viridis')
            axes[2,2].set_title('Top 10 Schema Types')
        else:
            axes[2,2].text(0.5, 0.5, 'No schema types found', ha='center')
            axes[2,2].set_title('Top 10 Schema Types')
            axes[2,2].axis('off')

        plt.tight_layout()
        plt.savefig(VISUAL_OUTPUT, dpi=300, bbox_inches='tight')
        plt.close(fig)
        self.logger.info(f"Visualizations saved to {VISUAL_OUTPUT}")
        
        self.logger.info(f"Visualizations saved to {VISUAL_OUTPUT}")



    def analyze_geo_hypothesis_impact(self, df: pd.DataFrame) -> Dict[str, Any]:
        """GEO 가설 지표들과 성능의 상관관계 분석"""
        geo_columns = [col for col in df.columns if col.startswith('geo_')]
        
        if not geo_columns:
            return {'error': 'No GEO metrics found'}
        
        # 복합 유사도와 각 GEO 지표 간 상관관계
        correlations = {}
        for col in geo_columns:
            if col in df.columns and 'composite_sim' in df.columns:
                corr = df[col].corr(df['composite_sim'])
                if not np.isnan(corr):
                    correlations[col] = float(corr)
        
        # GEO 복합 점수와 기존 복합 점수 비교
        comparison = {}
        if 'geo_composite_score' in df.columns and 'composite_sim' in df.columns:
            comparison = {
                'geo_vs_traditional_correlation': float(df['geo_composite_score'].corr(df['composite_sim'])),
                'geo_avg_score': float(df['geo_composite_score'].mean()),
                'traditional_avg_score': float(df['composite_sim'].mean())
            }
        
        return {
            'geo_correlations': correlations,
            'score_comparison': comparison,
            'top_geo_predictors': dict(sorted(correlations.items(), key=lambda x: abs(x[1]), reverse=True)[:5])
        }

    def create_geo_visualizations(self, df: pd.DataFrame):
        """GEO 가설 지표 전용 시각화 생성"""
        self.logger.info("Creating GEO hypothesis visualizations...")
        
        geo_columns = [col for col in df.columns if col.startswith('geo_')]
        if not geo_columns:
            self.logger.warning("No GEO metrics found for visualization")
            return
        
        # GEO 지표별 시각화
        fig, axes = plt.subplots(3, 3, figsize=(18, 15))
        fig.suptitle('GEO Hypothesis Analysis Results', fontsize=16)
        
        # 1. GEO 복합 점수 vs 전통적 유사도
        if 'geo_composite_score' in df.columns:
            axes[0,0].scatter(df['geo_composite_score'], df['composite_sim'], alpha=0.6)
            axes[0,0].set_xlabel('GEO Composite Score')
            axes[0,0].set_ylabel('Traditional Composite Similarity')
            axes[0,0].set_title('GEO Score vs Traditional Score')
        
        # 2. 권위성 지표 분포
        auth_cols = [col for col in geo_columns if 'authoritativeness' in col]
        if auth_cols:
            df[auth_cols[0]].hist(bins=20, ax=axes[0,1])
            axes[0,1].set_title('Authoritativeness Distribution')
        
        # 3. 통계 지표 분포
        stat_cols = [col for col in geo_columns if 'statistics' in col and 'score' in col]
        if stat_cols:
            df[stat_cols[0]].hist(bins=20, ax=axes[0,2])
            axes[0,2].set_title('Statistics Usage Distribution')
        
        # 4. 키워드 밀도 vs 성능
        kw_cols = [col for col in geo_columns if 'keyword_density' in col]
        if kw_cols:
            axes[1,0].scatter(df[kw_cols[0]], df['composite_sim'], alpha=0.6)
            axes[1,0].set_xlabel('Keyword Density')
            axes[1,0].set_ylabel('Composite Similarity')
            axes[1,0].set_title('Keyword Density vs Performance')
        
        # 5. 인용 점수 분포
        cite_cols = [col for col in geo_columns if 'citation' in col and 'score' in col]
        if cite_cols:
            df[cite_cols[0]].hist(bins=20, ax=axes[1,1])
            axes[1,1].set_title('Source Citations Distribution')
        
        # 6. 가독성 점수 분포
        read_cols = [col for col in geo_columns if 'flesch_score' in col]
        if read_cols:
            df[read_cols[0]].hist(bins=20, ax=axes[1,2])
            axes[1,2].set_title('Readability (Flesch) Distribution')
        
        # 7. 기술 용어 사용 vs 성능
        tech_cols = [col for col in geo_columns if 'technical' in col and 'score' in col]
        if tech_cols:
            axes[2,0].scatter(df[tech_cols[0]], df['composite_sim'], alpha=0.6)
            axes[2,0].set_xlabel('Technical Terms Score')
            axes[2,0].set_ylabel('Composite Similarity')
            axes[2,0].set_title('Technical Terms vs Performance')
        
        # 8. GEO 지표 간 상관관계 히트맵
        main_geo_cols = [
            col for col in geo_columns 
            if any(keyword in col for keyword in ['authoritative_score', 'statistics_score', 
                                                'keyword_density', 'citation_score', 
                                                'flesch_score', 'technical_score'])
        ]
        if len(main_geo_cols) > 1:
            geo_corr = df[main_geo_cols].corr()
            sns.heatmap(geo_corr, annot=True, cmap='coolwarm', center=0, ax=axes[2,1])
            axes[2,1].set_title('GEO Metrics Correlation')
        
        # 9. 어휘 다양성 분포
        vocab_cols = [col for col in geo_columns if 'type_token_ratio' in col]
        if vocab_cols:
            df[vocab_cols[0]].hist(bins=20, ax=axes[2,2])
            axes[2,2].set_title('Vocabulary Diversity (TTR)')
        
        plt.tight_layout()
        geo_output = VISUAL_OUTPUT.replace('.png', '_geo_hypothesis.png')
        plt.savefig(geo_output, dpi=300, bbox_inches='tight')
        plt.close()
        
        self.logger.info(f"GEO hypothesis visualizations saved to {geo_output}")

    def generate_geo_insights(self, df: pd.DataFrame) -> Dict[str, Any]:
        """GEO 가설 기반 인사이트 생성"""
        geo_analysis = self.analyze_geo_hypothesis_impact(df)
        
        # 상위 성능 예측 지표
        insights = {
            'geo_hypothesis_analysis': geo_analysis,
            'recommendations': self._generate_geo_recommendations(geo_analysis)
        }
        
        return insights
    
    def _generate_geo_recommendations(self, geo_analysis: Dict[str, Any]) -> List[str]:
        """GEO 분석 결과 기반 권장사항 생성"""
        recommendations = []
        
        if 'top_geo_predictors' in geo_analysis:
            predictors = geo_analysis['top_geo_predictors']
            
            for metric, correlation in list(predictors.items())[:3]:
                if abs(correlation) > 0.3:  # 중간 이상의 상관관계
                    if 'authoritativeness' in metric:
                        recommendations.append(
                            f"권위적 표현 사용 증대 (상관계수: {correlation:.3f}) - "
                            "'연구에 따르면', '전문가들은', '입증된' 등의 표현 활용"
                        )
                    elif 'statistics' in metric:
                        recommendations.append(
                            f"통계 데이터 포함 증대 (상관계수: {correlation:.3f}) - "
                            "구체적 수치, 퍼센트, 연도 등의 정량적 데이터 추가"
                        )
                    elif 'keyword_density' in metric:
                        recommendations.append(
                            f"키워드 밀도 최적화 (상관계수: {correlation:.3f}) - "
                            "자연스러운 키워드 반복으로 관련성 강화"
                        )
                    elif 'citation' in metric:
                        recommendations.append(
                            f"소스 인용 강화 (상관계수: {correlation:.3f}) - "
                            "신뢰할 수 있는 출처 인용 및 참조 링크 추가"
                        )
                    elif 'technical' in metric:
                        recommendations.append(
                            f"기술 용어 적절한 사용 (상관계수: {correlation:.3f}) - "
                            "전문 용어와 약어의 균형잡힌 활용"
                        )
        
        return recommendations