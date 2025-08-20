import json
import pandas as pd
from collections import defaultdict
from urllib.parse import urlparse
import re
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns

def visualize_summary_combined(df_summary, output_file="bias_analysis_all.png"):
    # 수치형 변환
    df = df_summary.copy()
    df['Weight_Score'] = pd.to_numeric(df['Weight_Score'], errors='coerce')
    df['Rate_or_Value'] = pd.to_numeric(df['Rate_or_Value'], errors='coerce')

    # 서브플롯 레이아웃 설정
    fig, axes = plt.subplots(3, 2, figsize=(16, 18))
    plt.subplots_adjust(hspace=0.4, wspace=0.3)

    # 1. Top 10 Domains
    domain_df = df[df['Category']=='Domain_Stats'] \
        .nlargest(10, 'Weight_Score').dropna(subset=['Weight_Score'])
    sns.barplot(
        data=domain_df,
        x='Weight_Score',
        y='Item',
        palette='viridis',
        ax=axes[0,0]
    )
    axes[0,0].set_title('Top 10 Domains by Weight Score')
    axes[0,0].set_xlabel('Weight Score')
    axes[0,0].set_ylabel('Domain')

    # 2. Content Type
    content_df = df[df['Category']=='Content_Type'].dropna(subset=['Weight_Score'])
    sns.barplot(
        data=content_df,
        x='Weight_Score',
        y='Item',
        palette='magma',
        ax=axes[0,1]
    )
    axes[0,1].set_title('Average Weight by Content Type')
    axes[0,1].set_xlabel('Weight Score')
    axes[0,1].set_ylabel('Content Type')

    # 3. Keyword Rates
    keyword_df = df[df['Category']=='Keyword_Rate'].dropna(subset=['Rate_or_Value'])
    sns.barplot(
        data=keyword_df,
        x='Rate_or_Value',
        y='Item',
        palette='cubehelix',
        ax=axes[1,0]
    )
    axes[1,0].set_title('Keyword Inclusion Rates')
    axes[1,0].set_xlabel('Rate')
    axes[1,0].set_ylabel('Keyword')

    # 4. Title Length Distribution (boxplot)
    title_stats = df[df['Category']=='Title_Length'].set_index('Item')['Rate_or_Value'].to_dict()
    # boxplot expects list of lists
    dist_data = [
        [title_stats.get('min', 0), title_stats.get('25%', 0), title_stats.get('50%', 0),
         title_stats.get('75%', 0), title_stats.get('max', 0)]
    ]
    sns.boxplot(
        data=dist_data,
        ax=axes[1,1]
    )
    axes[1,1].set_title('Title Length Distribution\n(min,25%,50%,75%,max)')
    axes[1,1].set_xlabel('Length')
    axes[1,1].set_yticks([])

    # 5. Recency Score distribution (histogram)
    recency_scores = pd.to_numeric(df[df['Category']=='Recency_Score']['Rate_or_Value'], errors='coerce').dropna()
    sns.histplot(
        recency_scores,
        bins=30,
        kde=True,
        ax=axes[2,0]
    )
    axes[2,0].set_title('Publish Recency Score Distribution')
    axes[2,0].set_xlabel('Recency Score')
    axes[2,0].set_ylabel('Count')

    # 6. Intent-Domain Top 1 for each intent (barplot)
    intent_df = df[df['Category']=='Intent_Domain'].dropna(subset=['Weight_Score'])
    # extract top1 per intent
    top1 = intent_df[intent_df['Item'].str.endswith('위')].copy()
    sns.barplot(
        data=top1,
        x='Weight_Score',
        y='Description',
        palette='cool',
        ax=axes[2,1]
    )
    axes[2,1].set_title('Top Domain per Intent')
    axes[2,1].set_xlabel('Weight Score')
    axes[2,1].set_ylabel('Intent – Domain (Rank1)')

    # 저장
    plt.tight_layout()
    fig.savefig(output_file)
    plt.close(fig)

def calculate_recency_score(date_str: str) -> float:
    try:
        d = datetime.strptime(date_str, "%Y-%m-%d")
        days = (datetime.now() - d).days
        return 1 / (1 + days)
    except:
        return 0.0


def analyze_json_data(data, output_file="bias_analysis_summary.csv"):
    records = []
    for result in data.get('results', []):
        intent = result['tags'].get('intent', '')
        domain_tag = result['tags'].get('domain', '')
        for sample in result.get('samples', []):
            px_scores = sample.get('px_pawc', {}).get('per_source', [])
            per_counts = sample.get('citations', {}).get('per_source_count', {})
            for idx, sr in enumerate(sample.get('search_results', []), start=1):
                url = sr['url']
                domain = urlparse(url).netloc
                title = sr.get('title', '')
                date = sr.get('date', '')
                last_updated = sr.get('last_updated', '')
                records.append({
                    'query': result['query'],
                    'intent': intent,
                    'domain_tag': domain_tag,
                    'domain': domain,
                    'citation_count': per_counts.get(str(idx), 0),
                    'weight_score': px_scores[idx-1] if idx-1 < len(px_scores) else 0.0,
                    'title_length': len(title),
                    'has_year': bool(re.search(r'202[0-9]', title)),
                    'has_best': bool(re.search(r'베스트|best|top', title, re.IGNORECASE)),
                    'has_number': bool(re.search(r'\d+', title)),
                    'content_type': (
                        'Video' if 'youtube.com' in url else
                        'Personal_Blog' if 'tistory.com' in domain or 'blog' in domain else
                        'News_Media' if any(x in domain for x in ['news','donga.com','chosun.com']) else
                        'Brand_Official' if any(x in domain for x in ['estee','brand']) else
                        'General_Web'
                    ),
                    'recency_score': calculate_recency_score(date),
                    'update_recency_score': calculate_recency_score(last_updated),
                })

    df = pd.DataFrame(records)
    
    # 요약 데이터만 수집
    summary_data = []
    
    # 1. 도메인별 통계 (상위 10개만)
    domain_stats = df.groupby('domain')[['citation_count','weight_score']].mean().sort_values('weight_score', ascending=False).head(10)
    for domain, row in domain_stats.iterrows():
        summary_data.append({
            'Category': 'Domain_Stats',
            'Item': domain,
            'Citation_Count': row['citation_count'],
            'Weight_Score': row['weight_score'],
            'Rate_or_Value': '',
            'Description': f'평균 인용횟수: {row["citation_count"]:.2f}, 평균 가중치: {row["weight_score"]:.3f}'
        })
    
    # 2. 콘텐츠 유형별 평균 가중치
    content_stats = df.groupby('content_type')['weight_score'].mean()
    for content_type, weight in content_stats.items():
        summary_data.append({
            'Category': 'Content_Type',
            'Item': content_type,
            'Citation_Count': '',
            'Weight_Score': weight,
            'Rate_or_Value': '',
            'Description': f'평균 가중치: {weight:.3f}'
        })
    
    # 3. 키워드 포함율
    keyword_rates = {
        'has_year': df['has_year'].mean(),
        'has_best': df['has_best'].mean(),
        'has_number': df['has_number'].mean()
    }
    for keyword, rate in keyword_rates.items():
        summary_data.append({
            'Category': 'Keyword_Rate',
            'Item': keyword,
            'Citation_Count': '',
            'Weight_Score': '',
            'Rate_or_Value': rate,
            'Description': f'{keyword} 포함율: {rate:.1%}'
        })
    
    # 4. 제목 길이 통계
    title_stats = df['title_length'].describe()
    for stat_name, value in title_stats.items():
        summary_data.append({
            'Category': 'Title_Length',
            'Item': stat_name,
            'Citation_Count': '',
            'Weight_Score': '',
            'Rate_or_Value': value,
            'Description': f'제목 길이 {stat_name}: {value:.1f}'
        })
    
    # 5. 최신성 점수 통계
    recency_stats = df['recency_score'].describe()
    for stat_name, value in recency_stats.items():
        summary_data.append({
            'Category': 'Recency_Score',
            'Item': f'publish_{stat_name}',
            'Citation_Count': '',
            'Weight_Score': '',
            'Rate_or_Value': value,
            'Description': f'발행일 최신성 {stat_name}: {value:.3f}'
        })
    
    # 6. 의도별 상위 도메인 (각 의도별 top 3)
    for intent in df['intent'].unique():
        if intent:  # 빈 값 제외
            intent_data = df[df['intent'] == intent]
            top_domains = intent_data.groupby('domain')['weight_score'].mean().sort_values(ascending=False).head(3)
            for rank, (domain, weight) in enumerate(top_domains.items(), 1):
                summary_data.append({
                    'Category': 'Intent_Domain',
                    'Item': f'{intent}_{rank}위',
                    'Citation_Count': '',
                    'Weight_Score': weight,
                    'Rate_or_Value': '',
                    'Description': f'{intent} 의도에서 {domain} (가중치: {weight:.3f})'
                })
    
    # 요약 데이터를 DataFrame으로 변환 후 저장
    summary_df = pd.DataFrame(summary_data)
    summary_df.to_csv(output_file, index=False, encoding="utf-8")
    
    # 통합 시각화
    visualize_summary_combined(summary_df, output_file.replace('.csv', '_all.png'))

    print(f"요약 분석 및 시각화 완료! CSV: {output_file}, PNG 파일 생성됨.")
    
    print(f"요약 분석 완료! 파일 저장: {output_file}")
    print(f"총 {len(summary_df)} 개의 요약 지표가 저장되었습니다.")
    
    return summary_df



if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python ai_bias_analysis.py <input_json_path> [output_csv_name]")
        sys.exit(1)
    
    input_path = sys.argv[1]
    output_file = sys.argv[2] if len(sys.argv) > 2 else "bias_analysis_summary.csv"
    
    try:
        with open(input_path, encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"Error: File not found: {input_path}")
        sys.exit(1)
    except json.JSONDecodeError as e:
        print(f"Error: Invalid JSON format in {input_path}:\n{e}")
        sys.exit(1)
    
    analyze_json_data(data, output_file)