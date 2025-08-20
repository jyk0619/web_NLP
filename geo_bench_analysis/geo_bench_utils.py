# geo_bench_utils.py

import logging

def setup_logger(name: str, level=logging.INFO):
    """로거 설정"""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter("[%(asctime)s] %(levelname)s %(name)s: %(message)s")
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger

# 텍스트 전처리 유틸
import re

def clean_text(text: str) -> str:
    """기본 텍스트 정리"""
    text = re.sub(r"\s+", " ", text).strip()
    return text
