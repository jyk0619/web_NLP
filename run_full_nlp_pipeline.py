# run_full_pipeline.py

import json
import os
from crawl_and_prepare import crawl_website, prepare_and_clean
from nlp_pipeline import NLPPipeline

def main():
    url = "https://www.caranddriver.com/rankings/best-family-cars"
    html = crawl_website(url)
    record = prepare_and_clean(html, url)

    pipeline = NLPPipeline(html, url)
    auth = pipeline.authority_analysis({"딥러닝","자연어처리","머신러닝"})
    cit  = pipeline.citation_detection()
    stats= pipeline.stats_detection()
    kws  = pipeline.keyword_analysis()
    schema = pipeline.run_schemaorg_analysis({
        "Product":["name","description","image","offers"],
        "FAQPage":["mainEntity"]
    })

    results = {
        "record": record,
        "authority": auth,
        "citation": cit,
        "stats": stats,
        "keywords": kws,
        "schema_org": schema
    }
    
    urlname = url.split("/")[-2] if url.endswith("/") else url.split("/")[-1]

    os.makedirs(f"./data/{urlname}", exist_ok=True)
    with open(f"./data/{urlname}/analysis_results.json","w",encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print("✅ analysis_results.json 생성 완료")

if __name__ == "__main__":
    main()