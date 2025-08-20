# geo_bench_config.py

# 환경설정 및 상수 정의
MODEL_NAME = 'all-MiniLM-L6-v2'
DATASET_NAME = 'GEO-Optim/geo-bench'
CRAWL_DELAY = 0.5  # 초 단위
SAMPLE_SIZE = 50  # 샘플 데이터 개수 (테스트용)
MAX_SAMPLES = 100  # 최대 분석 쌍 수

# 파일 경로
DETAILED_CSV = 'geo_analysis_detailed.csv'
SUMMARY_JSON = 'geo_analysis_summary.json'
VISUAL_OUTPUT = 'geo_analysis_results.png'
RESULTS_CSV = 'geo_test_result.csv'
