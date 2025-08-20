from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.chrome.options import Options
from webdriver_manager.chrome import ChromeDriverManager
from bs4 import BeautifulSoup
import time

def extract_dynamic_text(url):
    """동적 사이트의 모든 텍스트 추출"""
    # Chrome 옵션 설정
    options = Options()
    options.add_argument('--headless')
    options.add_argument('--no-sandbox')
    options.add_argument('--disable-dev-shm-usage')
    
    service = Service(ChromeDriverManager().install())
    driver = webdriver.Chrome(service=service, options=options)
    
    try:
        driver.get(url)
        
        # 페이지 완전 로딩 대기
        time.sleep(3)
        
        # 스크롤해서 모든 콘텐츠 로드
        last_height = driver.execute_script("return document.body.scrollHeight")
        
        while True:
            driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
            time.sleep(2)
            
            new_height = driver.execute_script("return document.body.scrollHeight")
            if new_height == last_height:
                break
            last_height = new_height
        
        # 완전히 로드된 HTML 가져오기
        html = driver.page_source
        
        # BeautifulSoup으로 텍스트 추출
        soup = BeautifulSoup(html, 'html.parser')
        
        # 불필요한 요소 제거
        for element in soup(['script', 'style', 'nav', 'footer']):
            element.decompose()
        
        all_text = soup.get_text(separator='\n', strip=True)
        
        return all_text
        
    finally:
        driver.quit()

# 사용
dynamic_text = extract_dynamic_text("https://www.samsung.com/sec/smartphones/galaxy-z-fold7/")
print(dynamic_text)  # 전체 텍스트

#텍스트 저장
with open("dynamic_text.txt", "w", encoding="utf-8") as f:
    f.write(dynamic_text)
