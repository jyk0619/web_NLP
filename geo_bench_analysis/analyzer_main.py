# analyzer_main.py (수정된 통합 리포트 및 시각화 포함 버전)

import numpy as np
import pandas as pd
from datasets import load_dataset
import json
from typing import List, Dict, Any, Union
import sys

from geo_bench_config import *
from geo_bench_utils import setup_logger, clean_text
from semantic_analyzer_geo import SemanticAnalyzer
from advanced_analysis import AdvancedAnalyzer
from ai_bias_analysis import analyze_json_data
from geo_hypothesis_analyzer import KOGEOHypothesisAnalyzer


def load_geo_bench_data() -> pd.DataFrame:
    """GEO-Bench 데이터셋 로드"""
    logger = setup_logger(__name__)
    logger.info(f"Loading dataset: {DATASET_NAME}")
    try:
        dataset = load_dataset(DATASET_NAME, "test")
        df = pd.DataFrame(dataset["test"])
        logger.info(f"Loaded {len(df)} records")
        return df
    except Exception as e:
        logger.error(f"Dataset loading failed: {e}")
        sys.exit(1)


def load_json_data(file_path: str) -> Dict[str, Any]:
    """JSON 파일에서 데이터 로드"""
    logger = setup_logger(__name__)
    logger.info(f"Loading JSON data from: {file_path}")
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        logger.info(f"Loaded JSON with {len(data.get('results', []))} results")
        return data
    except Exception as e:
        logger.error(f"JSON loading failed: {e}")
        sys.exit(1)


def prepare_query_source_pairs(
    data: Union[pd.DataFrame, Dict[str, Any]], max_samples: int = MAX_SAMPLES
) -> List[Dict[str, Any]]:
    """쿼리-소스 쌍 준비"""
    pairs = []
    logger = setup_logger(__name__)

    if isinstance(data, pd.DataFrame):
        logger.info("Processing DataFrame format")
        for idx, row in data.head(max_samples).iterrows():
            query = clean_text(row["query"])
            for source in row.get("sources", []):
                if isinstance(source, dict) and "url" in source:
                    pairs.append(
                        {
                            "query_id": idx,
                            "query": query,
                            "url": source["url"],
                            "source_text": source.get("text", ""),
                            "tags": row.get("tags", {}),
                        }
                    )
    elif isinstance(data, dict):
        logger.info("Processing JSON format")
        for result in data.get("results", [])[:max_samples]:
            query = clean_text(result.get("query", ""))
            query_id = result.get("query_id", 0)
            tags = result.get("tags", {})
            for source in result.get("sources", []):
                if isinstance(source, dict) and "url" in source:
                    pairs.append(
                        {
                            "query_id": query_id,
                            "query": query,
                            "url": source["url"],
                            "source_text": source.get("text", ""),
                            "tags": tags,
                        }
                    )
    else:
        raise ValueError("지원하지 않는 데이터 형식입니다.")

    logger.info(f"Prepared {len(pairs)} query-source pairs")
    return pairs


def analyze_pairs(pairs: List[Dict[str, Any]]) -> pd.DataFrame:
    """쿼리-소스 쌍 분석 실행"""
    logger = setup_logger(__name__)
    analyzer = SemanticAnalyzer()
    results = []

    logger.info(f"Analyzing {len(pairs)} query-source pairs...")
    for i, pair in enumerate(pairs, 1):
        try:
            logger.info(f"Processing {i}/{len(pairs)}: {pair['url']}")
            result = {
                "query_id": pair["query_id"],
                "query": pair["query"],
                "url": pair["url"],
                "tags": str(pair["tags"]),
                "body_text": "",  # ensure column exists
            }
            analysis = analyzer.analyze_pair(pair["query"], pair["url"])
            result.update(analysis)
            results.append(result)
        except Exception as e:
            logger.error(f"Error analyzing {pair['url']}: {e}")

    return pd.DataFrame(results)


def convert_np(obj):
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")


def save_results(df: pd.DataFrame, summary: Dict[str, Any]):
    """결과 저장"""
    logger = setup_logger(__name__)
    df.to_csv(DETAILED_CSV, index=False, encoding="utf-8")
    logger.info(f"Detailed results saved to {DETAILED_CSV}")

    with open(SUMMARY_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, default=convert_np)
    logger.info(f"Summary saved to {SUMMARY_JSON}")


def main(input_source: str = "dataset", file_path: str = None):
    logger = setup_logger(__name__)
    logger.info("=== GEO-Bench Analysis Started ===")

    # 1. 데이터 로드
    if input_source == "dataset":
        data = load_geo_bench_data()
    elif input_source == "json":
        if not file_path:
            logger.error("JSON file path is required")
            sys.exit(1)
        data = load_json_data(file_path)
    else:
        logger.error("Invalid input_source")
        sys.exit(1)

    # 2. 쿼리-소스 쌍 준비
    pairs = prepare_query_source_pairs(data, MAX_SAMPLES)

    # 3. 의미 분석
    results_df = analyze_pairs(pairs)
    if results_df.empty:
        logger.error("No successful analyses. Exiting.")
        return
    results_df.to_csv(RESULTS_CSV, index=False, encoding="utf-8")
    logger.info(f"Results saved to {RESULTS_CSV}")

    # 4. 고급 분석
    advanced = AdvancedAnalyzer()

    # 4-1. 표준 고급분석 인사이트
    summary_adv = advanced.generate_insights(results_df)
    # DataFrame으로 변환해 CSV 저장 (별도 변수)
    df_std = pd.json_normalize(summary_adv)
    df_std.to_csv('geo_summary_insights.csv', index=False, encoding="utf-8")

    # 4-2. GEO 가설 기반 인사이트
    insights_geo = advanced.generate_geo_insights(results_df)
    df_geo = pd.json_normalize(insights_geo)
    df_geo.to_csv('geo_advanced_insights.csv', index=False, encoding="utf-8")

    # 5. AI 편향 분석
    ai_bias_df = analyze_json_data(data)    # DataFrame 반환 가정
    # DataFrame을 dict로 변환
    ai_bias = ai_bias_df.to_dict(orient="records")

    # 6. GEO 가설 전체 본문 분석
    geo_analyzer = KOGEOHypothesisAnalyzer()
    all_body = " ".join(results_df["body_text"].dropna())
    geo_hypo = geo_analyzer.analyze_all_metrics(
        all_body, " ".join(results_df["query"].unique())
    )

    # 7. 통합 리포트 생성 (딕셔너리만)
    full_report = {
        "standard_advanced_insights": summary_adv,
        "geo_advanced_insights":      insights_geo,
        "ai_bias_analysis":           ai_bias,
        "geo_hypothesis_analysis":    geo_hypo,
    }

    # 8. JSON 저장 (convert_np 적용)
    with open(SUMMARY_JSON, "w", encoding="utf-8") as f:
        json.dump(full_report, f, ensure_ascii=False, indent=2, default=convert_np)

    print(f"Integrated report saved to {SUMMARY_JSON}")


    # 8. 시각화
    advanced.create_geo_visualizations(results_df)
    advanced.create_visualizations(results_df)


    logger.info("=== Analysis Complete ===")
    logger.info(f"Average composite similarity: {results_df['composite_sim'].mean():.3f}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "json" and len(sys.argv) > 2:
        main(input_source="json", file_path=sys.argv[2])
    else:
        main()
