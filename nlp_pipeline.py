
import re
import json
from datetime import datetime
from bs4 import BeautifulSoup
from konlpy.tag import Okt
from collections import Counter
import numpy as np

okt = Okt()

class NLPPipeline:
    def __init__(self, html: str, url: str):
        self.url = url
        self.timestamp = datetime.now().isoformat()

        # 1) 원본 soup: Schema.org 분석에 사용 (script 포함)
        self.soup_raw = BeautifulSoup(html, "lxml")

        # 2) 정제된 soup: 텍스트 추출용 (script, style 등 제거)
        soup_clean = BeautifulSoup(html, "lxml")
        self.clean_text = self._extract_clean_text(soup_clean)
        self.tokens = okt.morphs(self.clean_text)

    def authority_analysis(self, jargon_list: set) -> dict:
        total = len(self.tokens)
        count = sum(1 for t in self.tokens if t in jargon_list)
        return {"jargon_count": count, "jargon_ratio": round(count/total*100, 2) if total else 0}


    def citation_detection(self) -> dict:
        t = self.clean_text
        return {
            "출처": len(re.findall(r"출처[:：]\s*[^.\n]+", t)),
            "url": len(re.findall(r"https?://[^\s]+", t)),
            "bracket": len(re.findall(r"\[\d+\]", t)),
            "quotes": t.count('"') + t.count("“") + t.count("”")
        }


    def stats_detection(self) -> dict:
        t = self.clean_text
        return {
            "percent": len(re.findall(r"\d+%", t)),
            "units": len(re.findall(r"\d+\s?(건|명|원|USD|€|kg|km)", t)),
            "floats": len(re.findall(r"\d+\.\d+", t))
        }


    def keyword_analysis(self, top_n: int = 10, use_nouns: bool = True, stopwords: set = None) -> dict:
        text = self.clean_text
        if use_nouns:
            tokens = okt.nouns(text)
        else:
            tokens = []
            for word, pos in okt.pos(text):
                if pos in ("Noun", "Verb", "Adjective"):
                    tokens.append(word)
        tokens = [t for t in tokens if re.match(r"[가-힣A-Za-z0-9]+$", t)]
        if stopwords is None:
            stopwords = {"것","수","저","더","진짜","좋아요","합니다","있습니다","입니다","까지","저는","에서","하고","이다"}
        tokens = [t for t in tokens if t not in stopwords and len(t) > 1]
        freq = Counter(tokens)
        top_keywords = freq.most_common(top_n)
        return {"top_keywords": top_keywords}



    # Schema.org 분석
    class SchemaOrgAnalyzer:
        def __init__(self, soup):
            self.soup = soup
            self.items = self._collect_items()

        def _normalize_type(self, t):
            """@type 값이 list일 경우 문자열로 변환"""
            if isinstance(t, list):
                return ",".join(map(str, t))
            return str(t)

        def _collect_items(self):
            import html as html_lib
            items = []

            print("[SchemaOrgAnalyzer] === JSON-LD 전역 검색 시작 ===")
            scripts = self.soup.find_all("script", attrs={"type": lambda v: v and "ld+json" in v.lower()})
            print(f"  - 발견된 script 태그: {len(scripts)}개")

            for idx, script in enumerate(scripts, 1):
                print(f"  - Script {idx} 처리 중...")
                try:
                    json_text = script.get_text(strip=True)
                    print(f"    → JSON Text 길이: {len(json_text)}")
                    if not json_text:
                        print("    → 내용 없음 (skip)")
                        continue
                    json_text = html_lib.unescape(json_text)
                    jd = json.loads(json_text)

                    def add_entry(entry):
                        if isinstance(entry, dict):
                            entry_type = self._normalize_type(entry.get("@type", "Unknown"))
                            print(f"      → 아이템 추가: @type = {entry_type}")
                            items.append({"type": entry_type, "props": entry})
                        else:
                            print(f"      → 비정상 entry 타입: {type(entry)} (skip)")

                    if isinstance(jd, list):
                        print(f"    → 리스트 형식, {len(jd)}개 항목")
                        for e in jd:
                            add_entry(e)
                    elif isinstance(jd, dict):
                        if "@graph" in jd and isinstance(jd["@graph"], list):
                            print(f"    → @graph 포함, {len(jd['@graph'])}개 항목")
                            for e in jd["@graph"]:
                                add_entry(e)
                        else:
                            print("    → 단일 dict 형식")
                            add_entry(jd)
                except Exception as e:
                    print(f"[SchemaOrgAnalyzer] JSON-LD parse error: {e}")

            print("[SchemaOrgAnalyzer] === HTML 마크업 기반 검색 시작 ===")
            elems = self.soup.select("[itemscope][itemtype]")
            print(f"  - 발견된 itemscope 요소: {len(elems)}개")

            for el in elems:
                itype = self._normalize_type(el.get("itemtype", "").rsplit("/", 1)[-1] or "Unknown")
                print(f"    → itemtype: {itype}")
                props = {}

                for script in el.select("script[type*='ld+json']"):
                    try:
                        jd = json.loads(script.get_text(strip=True))
                        if isinstance(jd, dict):
                            props.update(jd)
                        elif isinstance(jd, list):
                            for e in jd:
                                if isinstance(e, dict): 
                                    props.update(e)
                    except:
                        pass

                for p in el.select("[itemprop]"):
                    key = p["itemprop"]
                    val = p.get("content") or p.get_text(strip=True)
                    props[key] = val

                items.append({"type": itype, "props": props})

            print(f"[SchemaOrgAnalyzer] 총 수집 아이템: {len(items)}개")
            return items

        def map_types(self):
            d = {}
            for itm in self.items:
                key = self._normalize_type(itm["type"])
                d.setdefault(key, []).append(itm["props"])
            return d

        def validate_props(self, required: dict):
            res = []
            for itm in self.items:
                key = self._normalize_type(itm["type"])
                rqs = required.get(key, [])
                if not rqs:
                    score, filled = None, {}
                else:
                    filled = {k: bool(itm["props"].get(k)) for k in rqs}
                    score = round(sum(filled.values()) / len(rqs) * 10, 2)
                res.append({"type": key, "filled": filled, "quality_score": score})
            return res

        def overall_quality(self, vals: list):
            scores = [v["quality_score"] for v in vals if v["quality_score"] is not None]
            return round(np.mean(scores), 2) if scores else 0.0



    # Schema.org 분석 실행
    def run_schemaorg_analysis(self, required_props: dict) -> dict:
        an = self.SchemaOrgAnalyzer(self.soup_raw)
        mapped = an.map_types()
        vals = an.validate_props(required_props)
        return {"items": mapped, "validations": vals, "overall_score": an.overall_quality(vals)}

    def _extract_clean_text(self, soup):
        for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
            tag.decompose()
        txt = soup.get_text(separator=" ", strip=True)
        return re.sub(r"\s+", " ", txt)

